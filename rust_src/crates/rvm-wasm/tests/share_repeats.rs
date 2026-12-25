//! Sharing repeated items (format v11) against the same files cooked without
//! it: every table must be identical and every placed item must have the
//! triangles it had before, where it had them. Skips without the samples.

use std::path::PathBuf;

use cooker_core::{CoarsenOptions, coarsen_tdp};
use rvm_core::io::MemSink;
use rvm_core::{ConvertOptions, convert_cooked};
use rvm_wasm::{cook_merged, to_cooker_model};

#[path = "../../cooker-core/tests/support/cooked_file.rs"]
mod cooked_file;
use cooked_file::{assert_same_model, to_v10};

fn samples() -> Vec<(String, Vec<u8>)> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../convertSamples/rvm");
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<(String, Vec<u8>)> = entries
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "RVM"))
        .map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            (name, std::fs::read(e.path()).unwrap())
        })
        .collect();
    files.sort();
    files
}

/// Every site cooked to `(full, coarse)`.
fn cook_sites(rvm: &[u8], share_repeats: bool) -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut sink = MemSink::new();
    let coarse = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let out = coarse.clone();
    convert_cooked(
        Box::new(rvm.to_vec()),
        &mut sink,
        &ConvertOptions {
            share_repeats,
            ..Default::default()
        },
        &mut |_| {},
        Box::new(move |merged, _| {
            let (full, coarse) = cook_merged(to_cooker_model(merged), false, true)?;
            out.borrow_mut().push(coarse.expect("coarse was asked for"));
            Ok(full)
        }),
    )
    .unwrap();
    let full = sink
        .into_files()
        .into_iter()
        .filter(|(name, _)| name.ends_with(".tdp"));
    let coarse = coarse.take();
    full.map(|(_, bytes)| bytes).zip(coarse).collect()
}

#[test]
fn shared_files_show_the_same_model() {
    let files = samples();
    if files.is_empty() {
        eprintln!("Huldra samples missing — skipping");
        return;
    }
    for (name, rvm) in files {
        let without = cook_sites(&rvm, false);
        let with = cook_sites(&rvm, true);
        assert_eq!(without.len(), with.len());
        for ((baked, baked_coarse), (shared, coarse)) in without.iter().zip(&with) {
            assert_same_model(&name, (baked, baked_coarse), (shared, coarse));
        }
    }
}

#[test]
fn files_with_a_raw_placement_table_still_read() {
    let Some((_, rvm)) = samples()
        .into_iter()
        .find(|(name, _)| name == "HA-TELE.RVM")
    else {
        eprintln!("Huldra samples missing — skipping");
        return;
    };
    for (shared, _) in cook_sites(&rvm, true) {
        let coarsen = |tdp: &[u8]| coarsen_tdp(tdp, CoarsenOptions::default()).unwrap();
        assert!(coarsen(&to_v10(&shared)) == coarsen(&shared));
    }
}
