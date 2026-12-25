//! Sharing repeated items (format v11) against the same files cooked without
//! it: identical tables, and every placed item with the triangles it had
//! before, where it had them. The tessellation is shared between placements
//! already, so nothing but the storage may change.

use std::collections::HashMap;
use std::path::PathBuf;

use cooker_core::{cook_model_both, CookOptions};
use step_core::convert::{convert_cooked, prepare, ConvertOptions, JobKind};
use step_core::io::{MemSink, MemTemp, SlotReader};
use step_core::merge::{ExternalMeshes, ExternalRecord};
use step_core::progress::NoProgress;
use step_core::tessellate::TessStats;
use step_wasm::to_cooker_model;

#[path = "../../cooker-core/tests/support/cooked_file.rs"]
mod cooked_file;
use cooked_file::assert_same_model;

const OPTS: CookOptions = CookOptions {
    compute_normals: false,
    dense_bounds: true,
    coarsen: None,
    spatial_order: true,
};

fn fixture(name: &str) -> Vec<u8> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../step-core/tests/fixtures");
    std::fs::read(dir.join(name)).unwrap()
}

/// The app's settings.
fn opts(share_repeats: bool) -> ConvertOptions {
    ConvertOptions {
        cleanup: true,
        share_repeats,
        ..Default::default()
    }
}

fn cook(step: &[u8], share_repeats: bool) -> (Vec<u8>, Vec<u8>) {
    let coarse = std::cell::RefCell::new(Vec::new());
    let mut out = MemSink::default();
    convert_cooked(
        Box::new(step.to_vec()),
        &mut out,
        &mut MemTemp::default(),
        &opts(share_repeats),
        &|merged| {
            let (full, small) =
                cook_model_both(to_cooker_model(merged), OPTS).map_err(|e| e.to_string())?;
            *coarse.borrow_mut() = small.bytes;
            Ok(full.bytes)
        },
    )
    .unwrap();
    (out.0, coarse.into_inner())
}

#[test]
fn a_shared_assembly_shows_the_same_model() {
    let step = fixture("as1_pe_203.stp");
    let (a, b) = (cook(&step, false), cook(&step, true));
    let checked = assert_same_model("as1_pe_203", (&a.0, &a.1), (&b.0, &b.1));
    assert_eq!((checked.placed, checked.items), (16, 18));
}

#[test]
fn a_single_part_is_written_as_before() {
    let step = fixture("colored.step");
    assert!(cook(&step, false) == cook(&step, true));
}

struct Slot(Vec<u8>);

impl SlotReader for Slot {
    fn read_at(&self, _: u32, offset: u64, buf: &mut [u8]) -> std::io::Result<usize> {
        let from = &self.0[offset as usize..];
        let n = from.len().min(buf.len());
        buf[..n].copy_from_slice(&from[..n]);
        Ok(n)
    }
}

/// Tessellated by sub-workers, as the app does it: the same file.
#[test]
fn fanned_out_tessellation_shares_the_same_way() {
    let step = fixture("as1_pe_203.stp");
    let mut worker = prepare(Box::new(step.clone()), &opts(false), &NoProgress).unwrap();
    let keys = worker.jobs().keys;
    let (mut bytes, mut records) = (Vec::new(), HashMap::new());
    worker
        .tessellate_jobs(
            JobKind::Products,
            &keys,
            &mut TessStats::default(),
            &NoProgress,
            &mut |key, record| {
                records.insert(
                    key,
                    ExternalRecord {
                        slot: 0,
                        offset: bytes.len() as u64,
                        len: record.len() as u32,
                    },
                );
                bytes.extend_from_slice(record);
                Ok(())
            },
        )
        .unwrap();
    let reader = Slot(bytes);
    let mut out = MemSink::default();
    prepare(Box::new(step.clone()), &opts(true), &NoProgress)
        .unwrap()
        .finish(
            &mut out,
            &mut MemTemp::default(),
            Some(&ExternalMeshes {
                records,
                reader: &reader,
            }),
            TessStats::default(),
            Some(&|merged| {
                cooker_core::cook_model(to_cooker_model(merged), OPTS)
                    .map(|o| o.bytes)
                    .map_err(|e| e.to_string())
            }),
            &NoProgress,
        )
        .unwrap();
    assert!(out.0 == cook(&step, true).0);
}
