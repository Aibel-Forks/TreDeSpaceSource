//! `step --tdp` against the import in the app: the same converter calls with
//! the same settings must give the same files, byte for byte.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use step_core::convert::{convert_cooked, ConvertOptions};
use step_core::io::{MemSink, MemTemp};
use step_wasm::{coarsen_full, cook_full, to_cooker_model};

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../step-core/tests/fixtures")
        .join(name)
}

/// An empty folder of this test's own.
fn out_dir(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn step(input: &Path, output: &Path, options: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_step"))
        .arg(input)
        .arg("-o")
        .arg(output)
        .args(options)
        .output()
        .unwrap()
}

/// The full and the coarse file the app makes.
fn app_files(input: &Path, share_repeats: bool) -> (Vec<u8>, Vec<u8>) {
    let opts = ConvertOptions {
        cleanup: true,
        share_repeats,
        ..Default::default()
    };
    let coarse = RefCell::new(Vec::new());
    let mut out = MemSink::default();
    convert_cooked(
        Box::new(std::fs::read(input).unwrap()),
        &mut out,
        &mut MemTemp::default(),
        &opts,
        &|merged| {
            let full = cook_full(to_cooker_model(merged), false, &mut |_, _| {})?;
            *coarse.borrow_mut() = coarsen_full(&full, &mut |_, _| {})?;
            Ok(full)
        },
    )
    .unwrap();
    (out.0, coarse.into_inner())
}

#[test]
fn the_files_are_the_ones_the_app_makes() {
    let dir = out_dir("same_as_app");
    let input = fixture("as1_pe_203.stp");
    let sharing: [&[&str]; 2] = [&[], &["--share-repeats"]];
    for (i, share) in sharing.into_iter().enumerate() {
        let (full, coarse) = app_files(&input, !share.is_empty());
        // on disk or in RAM, on one thread or several: the same files
        for (j, extra) in [["-t", "1"], ["-t", "4"], ["--memory-threshold", "1mb"]]
            .iter()
            .enumerate()
        {
            let output = dir.join(format!("m{i}{j}.tdp"));
            let options = [&["--tdp", "--coarse", "--cleanup-position"], share, extra].concat();
            let run = step(&input, &output, &options);
            assert!(run.status.success(), "{options:?}: {run:?}");
            assert!(std::fs::read(&output).unwrap() == full, "{options:?}");
            let small = std::fs::read(output.with_extension("coarse.tdp")).unwrap();
            assert!(small == coarse, "{options:?}: coarse");
        }
    }
    assert!(app_files(&input, true).0.len() < app_files(&input, false).0.len());
}

#[test]
fn a_single_entity_is_refused_and_writes_nothing() {
    let output = out_dir("single_entity").join("m.tdp");
    let input = fixture("as1_pe_203.stp");
    let text = std::fs::read_to_string(&input).unwrap();
    let face = text
        .lines()
        .find(|l| l.contains("ADVANCED_FACE"))
        .and_then(|l| l.split('=').next())
        .unwrap()
        .trim();
    let run = step(&input, &output, &["--tdp", "--filter", face]);
    assert_eq!(run.status.code(), Some(2), "{run:?}");
    assert!(!output.exists());

    let run = step(
        &input,
        &output,
        &["--tdp", "--filter", face, "--with-parent"],
    );
    assert!(run.status.success(), "{run:?}");
    assert!(output.exists());
}
