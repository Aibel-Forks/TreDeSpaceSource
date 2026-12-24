//! The item matcher against real models: watching an import must not change its
//! output, and an item called a repeat must really be the first one, moved.
//! Skips when the Huldra samples are absent.

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;

use rvm_core::io::MemSink;
use rvm_core::item_match::{ItemMatcher, ItemPart, Placement};
use rvm_core::rvm_parser::{CookHook, MetaNode, NodePrim};
use rvm_core::{ConvertOptions, convert_cooked, convert_cooked_observed};
use rvm_wasm::{cook_merged, to_cooker_model};

const TOLERANCE: f64 = 0.001;

/// Tessellated vertices may be further off than the control points: a ring
/// point adds the errors of two of them (√2), and f32 world coordinates round.
const VERTEX_TOLERANCE: f64 = 1.5 * TOLERANCE;

/// Facet tessellation may order its vertices differently per rotation, so they
/// are compared all with all; larger items would take too long in debug.
const MAX_FACET_VERTICES: usize = 300;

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

fn cook() -> CookHook {
    Box::new(|merged, _| Ok(cook_merged(to_cooker_model(merged), false, false)?.0))
}

fn match_item(
    matcher: &mut ItemMatcher,
    item: &MetaNode,
) -> Option<rvm_core::item_match::ItemMatch> {
    let parts: Vec<ItemPart> = item
        .primitives
        .iter()
        .map(|p| ItemPart {
            shape: p.shape.as_ref().expect("the hook sees source shapes"),
            transform: &p.world_transform,
        })
        .collect();
    matcher.place(&parts)
}

type Points = Vec<[f64; 3]>;

fn vertices(prims: &[NodePrim]) -> Vec<Points> {
    prims
        .iter()
        .map(|p| {
            p.vertices
                .chunks_exact(3)
                .map(|v| [v[0] as f64, v[1] as f64, v[2] as f64])
                .collect()
        })
        .collect()
}

fn distance(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt()
}

/// Largest distance from a vertex of `a` to the nearest one of `b`.
fn one_sided(a: &Points, b: &Points) -> f64 {
    a.iter()
        .map(|p| b.iter().map(|q| distance(p, q)).fold(f64::MAX, f64::min))
        .fold(0.0, f64::max)
}

/// Worst vertex error of one primitive, or `None` when it cannot be compared:
/// a radius on the edge between two segment counts, or a facet group too large.
fn vertex_error(first: &Points, copy: &Points, is_facets: bool, at: &Placement) -> Option<f64> {
    let moved: Points = first.iter().map(|p| at.apply(*p)).collect();
    if is_facets {
        let is_small = moved.len().max(copy.len()) <= MAX_FACET_VERTICES;
        return is_small.then(|| one_sided(&moved, copy).max(one_sided(copy, &moved)));
    }
    (moved.len() == copy.len()).then(|| {
        moved
            .iter()
            .zip(copy)
            .map(|(a, b)| distance(a, b))
            .fold(0.0, f64::max)
    })
}

#[test]
fn watching_the_items_does_not_change_the_output() {
    for (name, rvm) in samples() {
        let opts = ConvertOptions::default();
        let mut plain = MemSink::new();
        convert_cooked(
            Box::new(rvm.clone()),
            &mut plain,
            &opts,
            &mut |_| {},
            cook(),
        )
        .unwrap();

        let mut observed = MemSink::new();
        let mut matcher = ItemMatcher::new(TOLERANCE);
        convert_cooked_observed(
            Box::new(rvm),
            &mut observed,
            &opts,
            &mut |_| {},
            cook(),
            Box::new(move |item| {
                match_item(&mut matcher, item);
            }),
        )
        .unwrap();
        assert!(
            plain.into_files() == observed.into_files(),
            "{name}: output differs"
        );
    }
}

#[derive(Default)]
struct Compared {
    repeats: usize,
    prims: usize,
    skipped: usize,
    worst: f64,
}

#[test]
fn repeats_are_the_first_item_moved() {
    let files = samples();
    if files.is_empty() {
        eprintln!("Huldra samples missing — skipping");
        return;
    }
    // one matcher over all files, as in the report
    let matcher = Rc::new(RefCell::new(ItemMatcher::new(TOLERANCE)));
    let firsts: Rc<RefCell<Vec<Vec<Points>>>> = Rc::default();
    let compared: Rc<RefCell<Compared>> = Rc::default();
    for (name, rvm) in files {
        let (matcher, firsts, seen) = (matcher.clone(), firsts.clone(), compared.clone());
        convert_cooked_observed(
            Box::new(rvm),
            &mut MemSink::new(),
            &ConvertOptions::default(),
            &mut |_| {},
            Box::new(|_, _| Ok(Vec::new())),
            Box::new(move |item| {
                let found = match_item(&mut matcher.borrow_mut(), item).expect("usable item");
                assert!(found.max_error <= TOLERANCE);
                let own = vertices(&item.primitives);
                if found.new_shape.is_some() {
                    firsts.borrow_mut().push(own);
                    return;
                }
                let mut seen = seen.borrow_mut();
                seen.repeats += 1;
                let firsts = firsts.borrow();
                let first = &firsts[found.shape as usize];
                assert_eq!(first.len(), own.len(), "{name} {}: primitives", item.name);
                for (i, prim) in item.primitives.iter().enumerate() {
                    let is_facets = matches!(
                        prim.shape,
                        Some(rvm_core::geometry::GeometryShape::FacetGroup { .. })
                    );
                    match vertex_error(&first[i], &own[i], is_facets, &found.placement) {
                        None => seen.skipped += 1,
                        Some(error) => {
                            seen.prims += 1;
                            seen.worst = seen.worst.max(error);
                            assert!(
                                error <= VERTEX_TOLERANCE,
                                "{name} {}: primitive {i} is {error} m off",
                                item.name
                            );
                        }
                    }
                }
            }),
        )
        .unwrap();
    }

    let c = compared.borrow();
    eprintln!(
        "{} repeats, {} primitives compared, {} skipped, worst {:.3} mm",
        c.repeats,
        c.prims,
        c.skipped,
        c.worst * 1000.0
    );
    assert!(c.repeats > 1000, "the samples hold thousands of repeats");
    assert!(c.skipped * 50 < c.prims, "too many primitives not compared");
}
