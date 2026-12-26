//! Sharing repeated items (format v11) against the same files cooked without
//! it: every table must be identical and every placed item must have the
//! triangles it had before, where it had them. Skips without the samples
//! (`convertSamples/ifc/fetch-samples.sh`).

use std::path::PathBuf;

use ifc_core::{ConvertOptions, convert_cooked};
use ifc_wasm::{cook_merged, to_cooker_model};

#[path = "../../cooker-core/tests/support/cooked_file.rs"]
mod cooked_file;
use cooked_file::assert_same_model;

fn sample(name: &str) -> Option<Vec<u8>> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../convertSamples/ifc");
    let bytes = std::fs::read(dir.join(name)).ok();
    if bytes.is_none() {
        eprintln!("{name} missing — skipping");
    }
    bytes
}

/// The one output file, full and coarse, at the app's settings.
fn cook(ifc: &[u8], share_repeats: bool) -> (Vec<u8>, Vec<u8>) {
    let opts = ConvertOptions {
        recenter: false,
        ..Default::default()
    };
    let coarse = std::cell::RefCell::new(Vec::new());
    let out = convert_cooked(ifc, &opts, &|merged, _| {
        let model = to_cooker_model(merged, share_repeats);
        let (full, small) = cook_merged(model, false, true)?;
        *coarse.borrow_mut() = small.expect("coarse was asked for");
        Ok(full)
    })
    .unwrap();
    let full = out.files.into_iter().find(|f| f.name.ends_with(".tdp"));
    (full.unwrap().bytes, coarse.into_inner())
}

#[test]
fn shared_files_show_the_same_model() {
    // (file, items placed at least, items)
    let samples = [
        ("great-court-roof.ifc", 4400, 5178),
        ("Infra-Bridge.ifc", 36, 48),
        ("Infra-Road.ifc", 50, 53),
    ];
    for (name, least, items) in samples {
        let Some(ifc) = sample(name) else {
            continue;
        };
        let (a, b) = (cook(&ifc, false), cook(&ifc, true));
        let checked = assert_same_model(name, (&a.0, &a.1), (&b.0, &b.1));
        eprintln!(
            "{name}: {} of {} items share {} shapes, {:.2} mm off at most",
            checked.placed,
            checked.items,
            checked.shapes,
            checked.worst_m * 1000.0
        );
        assert_eq!(checked.items, items, "{name}");
        assert!(checked.worst_m < 0.0005, "{name}: {} m off", checked.worst_m);
        assert!(checked.placed >= least, "{name}: {}", checked.placed);
        assert!(b.0.len() < a.0.len(), "{name}: not smaller");
    }
}

#[test]
fn a_file_without_repeats_is_written_as_before() {
    let Some(ifc) = sample("1019-column.ifc") else {
        return;
    };
    assert!(cook(&ifc, false) == cook(&ifc, true));
}
