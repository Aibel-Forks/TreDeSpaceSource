//! Reads cooked `.tdp` files back into items and triangles, and compares a file
//! with shared repeats (format v11) against the same model cooked without. Used
//! by the `share_repeats` tests of the converter crates.
#![allow(dead_code)] // no test uses all of it

use std::collections::HashMap;

use bytemuck::Pod;
use cad_format::{
    ColorGroupHeader, HierarchyEntry, HierarchySectionHeader, IdItemEntry, ItemsSectionHeader,
    MeshletDesc, ModelFileHeader,
};
use cooker_core::{CoarsenOptions, PlacementEntry, coarsen_tdp};

/// The cooker's own limit plus f32 world coordinates and quantization.
const MAX_ERROR_M: f64 = 0.003;
/// Corners are compared all with all; larger items only by count and box.
const MAX_COMPARED_VERTICES: usize = 400;

type Point = [f64; 3];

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
pub type Corners = Vec<Point>;

pub struct Decoded {
    pub version: u32,
    bounds: Vec<u8>,
    /// Group and range per dense item.
    pub items: Vec<(u16, u32)>,
    /// Name pool, hierarchy, id table and cell table, byte for byte.
    tables: Vec<u8>,
    pub ids: Vec<Vec<u32>>,
    corners: Vec<Vec<Corners>>,
    pub placements: Vec<PlacementEntry>,
}

impl Decoded {
    /// An item's triangles in world space, placed or not.
    pub fn world(&self, item: usize) -> Corners {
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

pub fn decode_file(b: &[u8]) -> Decoded {
    let h: ModelFileHeader = read(b, 0);
    let version = h.format_version;
    let groups_at = if version == 11 { 272 } else { 256 };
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

    let placements = if version == 11 {
        decode(b, read(b, 256), read(b, 268), read::<u32>(b, 264) as usize)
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

/// A v11 file as the unreleased v10 had it: the placement table raw, and the
/// library's colour-group index where v11 has the compressed size.
pub fn to_v10(v11: &[u8]) -> Vec<u8> {
    let mut b = v11.to_vec();
    let groups: u32 = read(v11, 8);
    let table = decode_file(v11).placements;
    b[4..8].copy_from_slice(&10u32.to_ne_bytes());
    b[256..264].copy_from_slice(&(v11.len() as u64).to_ne_bytes());
    b[268..272].copy_from_slice(&(groups - 1).to_ne_bytes());
    b.extend_from_slice(bytemuck::cast_slice(&table));
    b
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

pub fn box_of(c: &Corners) -> [Point; 2] {
    let mut out = [[f64::MAX; 3], [f64::MIN; 3]];
    for p in c {
        for k in 0..3 {
            out[0][k] = out[0][k].min(p[k]);
            out[1][k] = out[1][k].max(p[k]);
        }
    }
    out
}

pub fn distance(a: &Point, b: &Point) -> f64 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt()
}

/// Largest distance from a corner of `a` to the nearest one of `b`.
fn one_sided(a: &Corners, b: &Corners) -> f64 {
    a.iter()
        .map(|p| b.iter().map(|q| distance(p, q)).fold(f64::MAX, f64::min))
        .fold(0.0, f64::max)
}

pub fn assert_same_tables(baked: &Decoded, shared: &Decoded, what: &str) {
    let groups = baked.ids.len();
    assert_eq!(shared.ids.len(), groups + 1, "{what}: one library group");
    assert!(shared.ids[..groups] == baked.ids[..], "{what}: draw ranges");
    assert!(shared.items == baked.items, "{what}: items");
    assert!(shared.tables == baked.tables, "{what}: hierarchy or cells");
    assert!(shared.bounds == baked.bounds, "{what}: bounds");
}

/// One model compared: item counts and the largest error found.
pub struct Checked {
    pub items: usize,
    pub placed: usize,
    pub shapes: usize,
    pub worst_m: f64,
}

/// `shared` must show the same model as `baked`: identical tables, every
/// placed item with the triangles it had where it had them, every other item
/// untouched, and the coarse variants with the same placements.
pub fn assert_same_model(
    name: &str,
    (baked, baked_coarse): (&[u8], &[u8]),
    (shared, shared_coarse): (&[u8], &[u8]),
) -> Checked {
    let (a, b) = (decode_file(baked), decode_file(shared));
    assert_eq!(a.version, 9);
    assert_eq!(b.version, 11, "{name}: nothing shared");
    assert_same_tables(&a, &b, name);

    let mut worst = 0.0f64;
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
    assert!(uses.values().all(|&n| n > 1), "{name}: a shape used once");

    let is_placed = |item: usize| {
        b.placements
            .binary_search_by_key(&(item as u32), |p| p.item)
            .is_ok()
    };
    for item in (0..a.items.len()).filter(|&i| !is_placed(i)) {
        assert!(a.world(item) == b.world(item), "{name} item {item} changed");
    }

    // the viewer swaps full and coarse in place: same tables, same placements
    let c = decode_file(shared_coarse);
    assert_same_tables(&decode_file(baked_coarse), &c, "coarse");
    assert!(c.placements == b.placements, "{name}: coarse placements");
    let rebuilt = coarsen_tdp(shared, CoarsenOptions::default()).unwrap();
    let r = decode_file(&rebuilt);
    assert_same_tables(&a, &r, "coarse from the cooked file");
    assert!(r.placements == b.placements, "{name}: rebuilt placements");

    let checked = Checked {
        items: a.items.len(),
        placed: b.placements.len(),
        shapes: uses.len(),
        worst_m: worst,
    };
    eprintln!(
        "{name}: {} of {} items placed, {} shapes, worst {:.2} mm, {} -> {} bytes",
        checked.placed,
        checked.items,
        checked.shapes,
        checked.worst_m * 1000.0,
        baked.len(),
        shared.len()
    );
    checked
}
