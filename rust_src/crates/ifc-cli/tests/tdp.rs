//! `ifc --tdp` against the import in the app: the same converter calls with
//! the same settings must give the same files, byte for byte. Both sides run
//! natively here; the wasm build rounds differently in the last digit.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::process::Command;

use ifc_core::{ConvertOptions, SplitTier, convert_cooked};
use ifc_wasm::{cook_merged, to_cooker_model};

/// (name, bytes), sorted by name.
type Files = Vec<(String, Vec<u8>)>;

/// Downloaded by `convertSamples/ifc/fetch-samples.sh`.
fn samples() -> Vec<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../convertSamples/ifc");
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "ifc"))
        .collect();
    paths.sort();
    paths
}

fn app_files(input: &Path, split: SplitTier, share_repeats: bool) -> Files {
    let opts = ConvertOptions {
        split,
        source_name: input.file_name().unwrap().to_string_lossy().into_owned(),
        ..Default::default()
    };
    let coarse = RefCell::new(Files::new());
    let out = convert_cooked(&std::fs::read(input).unwrap(), &opts, &|merged, stem| {
        let (full, small) = cook_merged(to_cooker_model(merged, share_repeats), false, true)?;
        let name = format!("{stem}.coarse.tdp");
        coarse.borrow_mut().push((name, small.unwrap()));
        Ok(full)
    })
    .unwrap();
    let mut files = coarse.into_inner();
    files.extend(
        out.files
            .into_iter()
            .filter(|f| f.name.ends_with(".tdp"))
            .map(|f| (f.name, f.bytes)),
    );
    files.sort();
    files
}

fn cli_files(input: &Path, options: &[&str], dir: &Path) -> Files {
    let _ = std::fs::remove_dir_all(dir);
    let run = Command::new(env!("CARGO_BIN_EXE_ifc"))
        .arg("-i")
        .arg(input)
        .arg("-o")
        .arg(dir)
        .args(["--tdp", "--coarse"])
        .args(options)
        .output()
        .unwrap();
    assert!(run.status.success(), "{}: {run:?}", input.display());
    assert!(dir.join("status_file.json").exists());
    let mut files: Files = std::fs::read_dir(dir)
        .unwrap()
        .flatten()
        .map(|e| (e.file_name().to_string_lossy().into_owned(), e.path()))
        .filter(|(name, _)| name != "status_file.json")
        .map(|(name, path)| (name, std::fs::read(path).unwrap()))
        .collect();
    files.sort();
    files
}

#[test]
fn the_files_are_the_ones_the_app_makes() {
    let samples = samples();
    if samples.is_empty() {
        eprintln!("IFC samples missing — skipping");
        return;
    }
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("ifc_same_as_app");
    let mut cooked = 0;
    for input in &samples {
        let runs: [(SplitTier, bool, &[&str]); 3] = [
            (SplitTier::None, false, &[]),
            (SplitTier::None, true, &["--share-repeats"]),
            (SplitTier::Storey, false, &["--split", "storey"]),
        ];
        for (split, share, options) in runs {
            let app = app_files(input, split, share);
            let cli = cli_files(input, options, &dir);
            let names = |f: &Files| f.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>();
            assert_eq!(names(&app), names(&cli), "{} {options:?}", input.display());
            assert!(app == cli, "{} {options:?}: bytes", input.display());
            cooked += cli.len();
        }
    }
    assert!(cooked > 0, "no IFC sample produced a file");
}
