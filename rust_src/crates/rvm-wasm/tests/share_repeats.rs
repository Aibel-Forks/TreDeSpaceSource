//! Sharing repeated items (format v10) against the same files cooked without
//! it: every table must be identical and every placed item must have the
//! triangles it had before, where it had them. Skips without the samples.

use std::collections::HashMap;
use std::path::PathBuf;

use bytemuck::Pod;
use cad_format::{
    ColorGroupHeader, HierarchyEntry, HierarchySectionHeader, IdItemEntry, ItemsSectionHeader,
    MeshletDesc, ModelFileHeader,
};
use cooker_core::{CoarsenOptions, PlacementEntry, coarsen_tdp};
use rvm_core::io::MemSink;
use rvm_core::{ConvertOptions, convert_cooked};
use rvm_wasm::{cook_merged, to_cooker_model};

/// The cooker's own limit plus f32 world coordinates and quantization.
const MAX_ERROR_M: f64 = 0.003;
/// Corners are compared all with all; larger items only by count and box.
const MAX_COMPARED_VERTICES: usize = 400;

type Point = [f64; 3];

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

fn read<T: Pod>(b: &[u8], at: usize) -> T {
    bytemuck::pod_read_unaligned(&b[at..at + size_of::<T>()])
}

fn read_vec<T: Pod>(b: &[u8], at: usize, count: usize) -> Vec<T> {
    (0..count)
        .map(|i| read(b, at + i * size_of::<T>()))
        .collect()
}

fn decode<T: Clone + Default>(b: &[u8], at: u64, size: u32, count: usize) -> Vec<T> {
    if count == 0 {
        return Vec::new();
    }
    let at = at as usize;
    meshopt::decode_vertex_buffer(&b[at..at + size as usize], count).unwrap()
}

/// One draw range's triangles as a flat corner list.
type Corners = Vec<Point>;

struct Decoded {
    version: u32,
    bounds: Vec<u8>,
    /// Group and range per dense item.
    items: Vec<(u16, u32)>,
    /// Name pool, hierarchy, id table and cell table, byte for byte.
    tables: Vec<u8>,
    ids: Vec<Vec<u32>>,
    corners: Vec<Vec<Corners>>,
    placements: Vec<PlacementEntry>,
}

impl Decoded {
    /// An item's triangles in world space, placed or not.
    fn world(&self, item: usize) -> Corners {
        let found = self
            .placements
            .binary_search_by_key(&(item as u32), |p| p.item);
        let Ok(at) = found else {
            let (cg, dr) = self.items[item];
            return self.corners[cg as usize][dr as usize].clone();
        };
        let p = &self.placements[at];
        let shape = &self.corners.last().unwrap()[p.shape as usize];
        shape.iter().map(|&c| place(p, c)).collect()
    }
}

fn place(p: &PlacementEntry, v: Point) -> Point {
    let [x, y, z, w] = p.rotation.map(f64::from);
    let cross = |a: Point, b: Point| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let t = cross([x, y, z], v).map(|c| 2.0 * c);
    let u = cross([x, y, z], t);
    [0, 1, 2].map(|k| v[k] + w * t[k] + u[k] + p.translation[k] as f64)
}

fn decode_file(b: &[u8]) -> Decoded {
    let h: ModelFileHeader = read(b, 0);
    let version = h.format_version;
    let groups_at = if version == 10 { 272 } else { 256 };
    let (mut ids, mut corners) = (Vec::new(), Vec::new());
    for g in 0..h.color_group_count as usize {
        let cg: ColorGroupHeader = read(b, groups_at + g * size_of::<ColorGroupHeader>());
        let (group_ids, group_corners) = decode_group(b, &cg);
        ids.push(group_ids);
        corners.push(group_corners);
    }
    let ish: ItemsSectionHeader = read(b, h.items_offset as usize);
    let n = ish.item_count as usize;
    let cgs: Vec<u16> = read_vec(b, ish.item_to_color_group_offset as usize, n);
    let drs: Vec<u32> = read_vec(b, ish.item_to_draw_range_idx_offset as usize, n);

    let hsh: HierarchySectionHeader = read(b, h.hierarchy_offset as usize);
    let mut tables = Vec::new();
    let mut keep = |at: u64, len: usize| {
        tables.extend_from_slice(&b[at as usize..at as usize + len]);
    };
    keep(hsh.name_pool_offset, hsh.name_pool_len as usize);
    keep(
        hsh.entries_offset,
        hsh.entry_count as usize * size_of::<HierarchyEntry>(),
    );
    keep(
        hsh.id_item_offset,
        hsh.id_item_count as usize * size_of::<IdItemEntry>(),
    );
    keep(read(b, 240), read::<u32>(b, 248) as usize * 32);

    let placements = if version == 10 {
        assert_eq!(read::<u32>(b, 268) + 1, h.color_group_count);
        read_vec(
            b,
            read::<u64>(b, 256) as usize,
            read::<u32>(b, 264) as usize,
        )
    } else {
        Vec::new()
    };
    Decoded {
        version,
        bounds: [&b[48..72], &b[216..240]].concat(),
        items: cgs.into_iter().zip(drs).collect(),
        tables,
        ids,
        corners,
        placements,
    }
}

fn decode_group(b: &[u8], cg: &ColorGroupHeader) -> (Vec<u32>, Vec<Corners>) {
    let d = cg.draw_range_count as usize;
    let table: Vec<u32> = read_vec(b, cg.draw_range_offset as usize, d * 5);
    let descs: Vec<[u32; 10]> = decode(
        b,
        cg.meshlet_desc_offset,
        cg.meshlet_desc_csize,
        cg.meshlet_count as usize,
    );
    let tris: Vec<[u8; 4]> = decode(
        b,
        cg.meshlet_tris_offset,
        cg.meshlet_tris_csize,
        cg.meshlet_tri_byte_count as usize / 4,
    );
    let tris = tris.concat();
    let quantized: Vec<[u16; 6]> = decode(
        b,
        cg.meshlet_positions_offset,
        cg.meshlet_positions_csize,
        (cg.local_vert_count as usize).div_ceil(2),
    );
    let quantized = quantized.concat();
    let corners = (0..d)
        .map(|r| {
            let first = table[d * 3 + r] as usize;
            let count = table[d * 4 + r] as usize;
            let mut out = Corners::new();
            for desc in &descs[first..first + count] {
                let m: MeshletDesc = bytemuck::cast(*desc);
                let t = m.triangle_offset as usize;
                for &local in &tris[t..t + m.triangle_count as usize * 3] {
                    let v = (m.vertex_offset as usize + local as usize) * 3;
                    out.push([0, 1, 2].map(|k| {
                        m.aabb_min[k] as f64 + quantized[v + k] as f64 * m.aabb_scale[k] as f64
                    }));
                }
            }
            out
        })
        .collect();
    (table[..d].to_vec(), corners)
}

fn box_of(c: &Corners) -> [Point; 2] {
    let mut out = [[f64::MAX; 3], [f64::MIN; 3]];
    for p in c {
        for k in 0..3 {
            out[0][k] = out[0][k].min(p[k]);
            out[1][k] = out[1][k].max(p[k]);
        }
    }
    out
}

fn distance(a: &Point, b: &Point) -> f64 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt()
}

/// Largest distance from a corner of `a` to the nearest one of `b`.
fn one_sided(a: &Corners, b: &Corners) -> f64 {
    a.iter()
        .map(|p| b.iter().map(|q| distance(p, q)).fold(f64::MAX, f64::min))
        .fold(0.0, f64::max)
}

fn assert_same_tables(baked: &Decoded, shared: &Decoded, what: &str) {
    let groups = baked.ids.len();
    assert_eq!(shared.ids.len(), groups + 1, "{what}: one library group");
    assert!(shared.ids[..groups] == baked.ids[..], "{what}: draw ranges");
    assert!(shared.items == baked.items, "{what}: items");
    assert!(shared.tables == baked.tables, "{what}: hierarchy or cells");
    assert!(shared.bounds == baked.bounds, "{what}: bounds");
}

#[test]
fn shared_files_show_the_same_model() {
    let (mut placed, mut baked_bytes, mut shared_bytes, mut worst) = (0, 0, 0, 0.0f64);
    let mut items = 0;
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
            baked_bytes += baked.len();
            shared_bytes += shared.len();
            let (a, b) = (decode_file(baked), decode_file(shared));
            assert_eq!(a.version, 9);
            assert_eq!(b.version, 10, "{name}: nothing shared");
            assert_same_tables(&a, &b, &name);
            items += a.items.len();
            placed += b.placements.len();

            let mut uses: HashMap<u32, usize> = HashMap::new();
            for p in &b.placements {
                *uses.entry(p.shape).or_default() += 1;
                let item = p.item as usize;
                let (own, now) = (a.world(item), b.world(item));
                assert_eq!(own.len(), now.len(), "{name} item {item}: triangles");
                let (x, y) = (box_of(&own), box_of(&now));
                let off = distance(&x[0], &y[0]).max(distance(&x[1], &y[1]));
                assert!(
                    off <= 2.0 * MAX_ERROR_M,
                    "{name} item {item}: box {off} m off"
                );
                if own.len() <= MAX_COMPARED_VERTICES {
                    let error = one_sided(&own, &now).max(one_sided(&now, &own));
                    worst = worst.max(error);
                    assert!(error <= MAX_ERROR_M, "{name} item {item}: {error} m off");
                }
            }
            eprintln!(
                "{name}: {} of {} items placed, {} shapes, {} -> {} bytes",
                b.placements.len(),
                a.items.len(),
                uses.len(),
                baked.len(),
                shared.len()
            );
            assert!(uses.values().all(|&n| n > 1), "{name}: a shape used once");

            // items that were not placed are untouched
            for item in 0..a.items.len() {
                if b.placements
                    .binary_search_by_key(&(item as u32), |p| p.item)
                    .is_err()
                {
                    assert!(a.world(item) == b.world(item), "{name} item {item} changed");
                }
            }

            // the viewer swaps full and coarse in place: same tables, same placements
            let c = decode_file(coarse);
            assert_same_tables(&decode_file(baked_coarse), &c, "coarse");
            assert!(c.placements == b.placements, "{name}: coarse placements");
            let rebuilt = coarsen_tdp(shared, CoarsenOptions::default()).unwrap();
            let r = decode_file(&rebuilt);
            assert_same_tables(&a, &r, "coarse from the cooked file");
            assert!(r.placements == b.placements, "{name}: rebuilt placements");
        }
    }
    eprintln!(
        "{placed} of {items} items placed, worst {:.2} mm, {baked_bytes} -> {shared_bytes} bytes",
        worst * 1000.0
    );
}
