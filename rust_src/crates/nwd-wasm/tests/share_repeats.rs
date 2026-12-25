//! Sharing repeated items (format v11) against the same files cooked without
//! it. Skips without the samples.
//!
//! With the vertex weld off the two must be the same model down to the
//! tables. With it, copies of one shape are welded alike instead of each on
//! its own spot of the world grid, so there an item may differ by that grid.

use std::collections::HashMap;
use std::path::PathBuf;

use nwd_core::convert::{convert_stream_cooked, ConvertOptions};
use nwd_wasm::{cook_merged, to_cooker_model};

#[path = "../../cooker-core/tests/support/cooked_file.rs"]
mod cooked_file;
use cooked_file::{assert_same_model, box_of, decode_file, distance, Corners, Decoded};

/// One file per loader the converter tells apart: RVM (translated records and
/// parametric parts), Revit (rotated and mirrored records, feet).
const SAMPLES: [&str; 5] = [
    "huldra/HDA-ASB-CD2.nwd",
    "huldra/HDA-ASB-HA.nwd",
    "aps-params-test-desks/params_test_desks.nwd",
    "clash-detection-matrix-automation/Architectural.nwc",
    "clash-detection-matrix-automation/Mechanical.nwc",
];

/// Diagonal of a cell of the default weld grid (1 cm).
const WELD_CELL_DIAGONAL_M: f64 = 0.0174;

/// Every root cooked to `(name, full, coarse)`.
fn cook_roots(rel: &str, opts: ConvertOptions) -> Vec<(String, Vec<u8>, Vec<u8>)> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../convertSamples/nwd")
        .join(rel);
    let Ok(nwd) = std::fs::read(path) else {
        eprintln!("{rel} missing — skipping");
        return Vec::new();
    };
    let mut out = Vec::new();
    convert_stream_cooked(
        &nwd,
        &opts,
        rel,
        &mut |merged, stem| {
            let (full, coarse) = cook_merged(to_cooker_model(merged), false, true)?;
            out.push((stem.to_string(), full, coarse.expect("coarse requested")));
            Ok(Vec::new())
        },
        &mut |_, _| Ok(()),
    )
    .expect("convert");
    out
}

#[test]
fn unwelded_files_show_the_same_model() {
    let opts = |share_repeats| ConvertOptions {
        cleanup_position: false,
        meshopt_threshold: 1.0,
        share_repeats,
        ..ConvertOptions::default()
    };
    for rel in SAMPLES {
        let (without, with) = (cook_roots(rel, opts(false)), cook_roots(rel, opts(true)));
        assert_eq!(without.len(), with.len());
        let mut placed = 0;
        for (a, b) in without.iter().zip(&with) {
            assert_eq!(a.0, b.0);
            // a root without repeats is written as before
            if a.1 == b.1 {
                assert!(a.2 == b.2, "{rel} {}: coarse", a.0);
                continue;
            }
            placed += assert_same_model(&a.0, (&a.1, &a.2), (&b.1, &b.2)).placed;
        }
        assert!(without.is_empty() || placed > 0, "{rel}: nothing shared");
    }
}

/// Item id → dense item. Library shapes are not items.
fn items_by_id(file: &Decoded) -> HashMap<u32, usize> {
    let id_of = |&(cg, dr): &(u16, u32)| file.ids[cg as usize][dr as usize];
    file.items
        .iter()
        .enumerate()
        .map(|(item, at)| (id_of(at), item))
        .collect()
}

/// How far an item's box is off; `None` when the item has no triangles left.
fn box_error(file: &Decoded, item: Option<&usize>, exact: &Corners) -> Option<f64> {
    let corners = file.world(*item?);
    if corners.is_empty() {
        return None;
    }
    let (x, y) = (box_of(exact), box_of(&corners));
    Some(distance(&x[0], &y[0]).max(distance(&x[1], &y[1])))
}

/// Measured against the unwelded geometry, because the weld itself drops thin
/// parts: sharing may bring such a part back, but must not lose one.
#[test]
fn welded_files_lose_nothing_more() {
    let opts = |cleanup_position, share_repeats| ConvertOptions {
        cleanup_position,
        share_repeats,
        meshopt_threshold: 1.0,
        ..ConvertOptions::default()
    };
    for rel in SAMPLES {
        let exact = cook_roots(rel, opts(false, false));
        let without = cook_roots(rel, opts(true, false));
        let with = cook_roots(rel, opts(true, true));
        for ((exact, without), with) in exact.iter().zip(&without).zip(&with) {
            let name = &exact.0;
            let [exact, without, with] = [&exact.1, &without.1, &with.1].map(|f| decode_file(f));
            let (before, after) = (items_by_id(&without), items_by_id(&with));
            for (id, item) in items_by_id(&exact) {
                let truth = exact.world(item);
                if truth.is_empty() {
                    continue;
                }
                let Some(allowed) = box_error(&without, before.get(&id), &truth) else {
                    continue; // welded away without sharing too
                };
                let error = box_error(&with, after.get(&id), &truth);
                assert!(
                    error.is_some_and(|e| e <= allowed + WELD_CELL_DIAGONAL_M),
                    "{rel} {name} id {id}: {error:?} m off, {allowed} m without sharing"
                );
            }
        }
    }
}
