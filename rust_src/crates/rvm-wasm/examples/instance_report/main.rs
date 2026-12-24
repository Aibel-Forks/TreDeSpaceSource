//! Instancing report: how much GPU memory an RVM model would save if repeated
//! items shared their geometry. It runs the app's own import (merged build and
//! cook), changes nothing about it, and writes no model files.
//!
//! ```text
//! cd rust_src
//! cargo run --release -p rvm-wasm --features optimize --example instance_report -- <file.rvm | folder>...
//! ```
//!
//! Run without arguments for the options.

mod cooked;
mod print;
mod stats;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use rvm_core::rvm_parser::CookHook;
use rvm_core::{
    ConvertOptions, InputHandle, OutputHandle, OutputSink, convert_cooked, convert_cooked_observed,
};
use rvm_wasm::{cook_merged, to_cooker_model};
use serde_json::{Value, json};

use stats::{Collector, MULTI_DRAW, Sizing, VERTEX_PULL};

const USAGE: &str = "\
usage: instance_report [options] <file.rvm | folder>...

  Give every file of a project in one run: the \"across zones\" rows compare them all.

  --match-mm <list>    largest allowed point error in mm (default 1,2.5)
  --level <n>          hierarchy level that splits zones, as in the Import Manager (default 0)
  --tolerance <m>      tessellation tolerance, as in the Import Manager (default 0.01)
  --lines              include RVM lines
  --mdi                sizes of the multi-draw path instead of vertex pull
  --top <n>            shapes to list (default 20)
  --json <path>        also write the report as JSON
  --check              import every file once more without the matcher: compares the
                       output byte for byte, and shows what matching costs";

// ── Peak memory ──────────────────────────────────────────────────────────────

/// Counts live Rust heap bytes, for the peak of each run.
struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            let now = LIVE.fetch_add(l.size(), Relaxed) + l.size();
            PEAK.fetch_max(now, Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) };
        LIVE.fetch_sub(l.size(), Relaxed);
    }
}

#[global_allocator]
static A: Counting = Counting;

// ── Input and output ─────────────────────────────────────────────────────────

/// Positional reads, so a large file is never held in memory.
struct FileInput {
    file: File,
    size: u64,
}

impl FileInput {
    fn open(path: &Path) -> io::Result<FileInput> {
        let file = File::open(path)?;
        let size = file.metadata()?.len();
        Ok(FileInput { file, size })
    }
}

impl InputHandle for FileInput {
    fn size(&self) -> u64 {
        self.size
    }

    #[cfg(unix)]
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
        std::os::unix::fs::FileExt::read_at(&self.file, buf, offset)
    }

    #[cfg(windows)]
    fn read_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<usize> {
        std::os::windows::fs::FileExt::seek_read(&self.file, buf, offset)
    }
}

/// Keeps one hash over every output (names and bytes), and no output.
struct HashSink(Rc<RefCell<u64>>);
struct HashOutput(Rc<RefCell<u64>>);

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn hash_into(hash: &RefCell<u64>, data: &[u8]) {
    let mut h = hash.borrow_mut();
    for &b in data {
        *h = (*h ^ b as u64).wrapping_mul(FNV_PRIME);
    }
}

impl OutputSink for HashSink {
    fn open(&mut self, name: &str) -> io::Result<Box<dyn OutputHandle>> {
        hash_into(&self.0, name.as_bytes());
        Ok(Box::new(HashOutput(self.0.clone())))
    }
}

impl OutputHandle for HashOutput {
    fn write(&mut self, buf: &[u8]) -> io::Result<()> {
        hash_into(&self.0, buf);
        Ok(())
    }
}

// ── Runs ─────────────────────────────────────────────────────────────────────

/// Time, peak memory and output hash of one import.
#[derive(Clone, Copy)]
struct Measured {
    seconds: f64,
    peak_bytes: usize,
    hash: u64,
}

pub struct Run {
    file: String,
    report: Measured,
    /// The same import without the matcher (`--check`).
    plain: Option<Measured>,
    warnings: usize,
}

impl Run {
    pub fn describe(&self) -> String {
        let show = |m: &Measured| {
            format!(
                "{:.1} s, peak {:.0} MB",
                m.seconds,
                m.peak_bytes as f64 / (1024.0 * 1024.0)
            )
        };
        let mut line = format!("{}: {}", self.file, show(&self.report));
        if let Some(plain) = &self.plain {
            let same = if plain.hash == self.report.hash {
                "output identical"
            } else {
                "OUTPUT DIFFERS"
            };
            line += &format!("; without matching {}; {same}", show(plain));
        }
        if self.warnings > 0 {
            line += &format!("; {} import warning(s)", self.warnings);
        }
        line
    }

    fn to_json(&self) -> Value {
        json!({
            "file": self.file,
            "seconds": self.report.seconds,
            "peak_memory": self.report.peak_bytes,
            "plain_seconds": self.plain.map(|p| p.seconds),
            "plain_peak_memory": self.plain.map(|p| p.peak_bytes),
            "output_identical": self.plain.map(|p| p.hash == self.report.hash),
            "warnings": self.warnings,
        })
    }
}

/// Import one file the way the app does; with a collector, show it every item.
fn import(
    path: &Path,
    opts: &ConvertOptions,
    collector: Option<&Rc<RefCell<Collector>>>,
) -> Result<(Measured, usize), String> {
    let input = Box::new(FileInput::open(path).map_err(|e| e.to_string())?);
    let hash = Rc::new(RefCell::new(FNV_OFFSET));
    let mut sink = HashSink(hash.clone());
    PEAK.store(LIVE.load(Relaxed), Relaxed);
    let start = Instant::now();

    let report = match collector {
        None => {
            let cook: CookHook =
                Box::new(|merged, _| Ok(cook_merged(to_cooker_model(merged), false, false)?.0));
            convert_cooked(input, &mut sink, opts, &mut |_| {}, cook)
        }
        Some(collector) => {
            let file = opts.source_name.clone();
            let cooking = collector.clone();
            let cook: CookHook = Box::new(move |merged, zone| {
                let names: HashMap<u32, String> = merged
                    .hierarchy
                    .iter()
                    .map(|(id, name, _)| (*id, name.clone()))
                    .collect();
                let bytes = cook_merged(to_cooker_model(merged), false, false)?.0;
                let costs = cooked::item_costs(&bytes)?;
                cooking
                    .borrow_mut()
                    .finish_zone(format!("{file} › {zone}"), &costs, &names);
                Ok(bytes)
            });
            let seeing = collector.clone();
            convert_cooked_observed(
                input,
                &mut sink,
                opts,
                &mut |_| {},
                cook,
                Box::new(move |item| seeing.borrow_mut().see_item(item)),
            )
        }
    }?;

    for w in &report.warnings {
        eprintln!("warning: {}: {w}", path.display());
    }
    let measured = Measured {
        seconds: start.elapsed().as_secs_f64(),
        peak_bytes: PEAK.load(Relaxed),
        hash: *hash.borrow(),
    };
    Ok((measured, report.warnings.len()))
}

// ── Command line ─────────────────────────────────────────────────────────────

struct Args {
    inputs: Vec<PathBuf>,
    opts: ConvertOptions,
    tolerances: Vec<f64>,
    sizing: Sizing,
    top: usize,
    json: Option<PathBuf>,
    check: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        inputs: Vec::new(),
        opts: ConvertOptions::default(),
        tolerances: vec![0.001, 0.0025],
        sizing: VERTEX_PULL,
        top: 20,
        json: None,
        check: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = || it.next().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--match-mm" => {
                args.tolerances = value()?
                    .split(',')
                    .map(|v| number::<f64>(v).map(|mm| mm / 1000.0))
                    .collect::<Result<_, _>>()?;
                if !args.tolerances.iter().all(|t| *t > 0.0) {
                    return Err("--match-mm must be above 0".into());
                }
            }
            "--level" => args.opts.level = number(&value()?)?,
            "--tolerance" => args.opts.tolerance = number(&value()?)?,
            "--top" => args.top = number(&value()?)?,
            "--json" => args.json = Some(value()?.into()),
            "--lines" => args.opts.include_line = true,
            "--mdi" => args.sizing = MULTI_DRAW,
            "--check" => args.check = true,
            flag if flag.starts_with('-') => return Err(format!("unknown option {flag}")),
            path => add_input(Path::new(path), &mut args.inputs)?,
        }
    }
    if args.inputs.is_empty() {
        return Err("no RVM files given".into());
    }
    Ok(args)
}

fn number<T: std::str::FromStr>(text: &str) -> Result<T, String> {
    text.trim()
        .parse()
        .map_err(|_| format!("not a valid number: {text}"))
}

/// A file as given, or every `.rvm` directly in a folder, sorted by name.
fn add_input(path: &Path, inputs: &mut Vec<PathBuf>) -> Result<(), String> {
    if !path.is_dir() {
        inputs.push(path.to_path_buf());
        return Ok(());
    }
    let entries = std::fs::read_dir(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut found: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("rvm")))
        .collect();
    found.sort();
    inputs.append(&mut found);
    Ok(())
}

fn main() -> ExitCode {
    if cfg!(not(feature = "optimize")) {
        eprintln!(
            "build with --features optimize: without it the mesh is not the one the app cooks"
        );
        return ExitCode::FAILURE;
    }
    let args = match parse_args() {
        Ok(args) => args,
        Err(e) => {
            eprintln!("{e}\n\n{USAGE}");
            return ExitCode::FAILURE;
        }
    };

    let collector = Rc::new(RefCell::new(Collector::new(&args.tolerances)));
    let mut runs = Vec::new();
    let mut is_ok = true;
    for path in &args.inputs {
        let file = path
            .file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        eprintln!("{file} …");
        let opts = ConvertOptions {
            source_name: file.clone(),
            ..args.opts.clone()
        };
        let run = (|| {
            let plain = match args.check {
                true => Some(import(path, &opts, None)?.0),
                false => None,
            };
            let (report, warnings) = import(path, &opts, Some(&collector))?;
            is_ok &= plain.is_none_or(|p| p.hash == report.hash);
            Ok::<Run, String>(Run {
                file,
                report,
                plain,
                warnings,
            })
        })();
        match run {
            Ok(run) => runs.push(run),
            Err(e) => {
                eprintln!("{}: {e}", path.display());
                is_ok = false;
            }
        }
    }

    let collector = collector.borrow();
    print::text(&collector, args.sizing, &runs, args.top);
    if let Some(path) = &args.json {
        let report = print::json(&collector, args.sizing, &runs, args.top);
        if let Err(e) = std::fs::write(path, format!("{report:#}\n")) {
            eprintln!("{}: {e}", path.display());
            is_ok = false;
        }
    }
    if is_ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
