//! Item-level instancing (FORMAT v11): one stored copy of the triangles that
//! several items share, plus one placement per item.
//!
//! The importer says which items are copies ([`MergedPlacement`]); this module
//! decides what is actually shared. Every item is checked triangle by triangle
//! against the shape it would be drawn with, because two items built from the
//! same source parameters can still tessellate differently: an end cap is
//! dropped where a neighbour covers it, a facet seam is turned to line up with
//! the next pipe. An item that does not match keeps its own triangles.
//!
//! Shapes become one extra colour group at the end of the file, the shape
//! library: one draw range per shape, in shape-local coordinates, owned by no
//! item. A placed item keeps its entry in every table with zero triangles of
//! its own, so ids, hierarchy, cells and bounds do not depend on sharing.

use bytemuck::{Pod, Zeroable};
use rustc_hash::FxHashMap;

use crate::cook::{ColorGroup, MergedPlacement};

/// Farthest a corner of a shared shape may sit from the item's own triangles,
/// in metres. The importers match source parameters to 1 mm; this leaves room
/// for f32 world coordinates and tessellation of parameters that differ by
/// that much.
const MAX_COPY_ERROR_M: f64 = 0.002;
/// Different tessellations kept per source shape before further items are
/// stored on their own.
const MAX_VARIANTS: usize = 8;
/// Stored bytes per index and per vertex: meshlet triangle corner and
/// quantized position.
const INDEX_BYTES: usize = 1;
const VERTEX_BYTES: usize = 8;
/// Rotations closer to none than this (quaternion vector part) are stored as
/// exactly none, which lets the viewer skip the rotation.
const NO_ROTATION_EPS: f64 = 1e-7;

type Vec3 = [f64; 3];
type Mat3 = [Vec3; 3];

/// One placed item, as the packed file holds it once the placement table is
/// decompressed: `world = rotate(q, local) + translation`.
///
/// # Layout (36 bytes, no implicit padding)
///
/// ```text
/// offset   size  field
///      0      4  item          dense item index
///      4      4  shape         draw range in the shape library
///      8     16  rotation      unit quaternion x, y, z, w
///     24     12  translation   world position of the shape's origin (Z-up)
/// total: 36
/// ```
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Zeroable, Pod, PartialEq)]
pub struct PlacementEntry {
    pub item: u32,
    pub shape: u32,
    pub rotation: [f32; 4],
    pub translation: [f32; 3],
}

/// The shape library and who is placed from it.
pub(crate) struct Shared {
    pub(crate) library: ColorGroup,
    pub(crate) placements: Vec<PlacementEntry>,
}

/// One item's draw range and how the source shape was moved to it.
struct Copy<'a> {
    item: u32,
    cg: usize,
    dr: usize,
    source: &'a MergedPlacement,
}

/// Copies whose triangles match those of the first one.
struct Variant<'a> {
    first: Copy<'a>,
    others: Vec<(Copy<'a>, Mat3, Vec3)>,
}

/// Move the triangles of repeated items into a shape library.
///
/// `all_items` is the dense item order. Draw ranges of items that end up
/// placed are emptied; everything else in the colour groups is left alone.
/// `None` when nothing is worth sharing, and then nothing was changed.
pub(crate) fn share_repeats(
    color_groups: &mut [ColorGroup],
    all_items: &[(u32, u16, u32)],
    sources: &[MergedPlacement],
) -> Option<Shared> {
    let groups = group_copies(color_groups, all_items, sources);
    let mut library = Library::default();
    let mut placements = Vec::new();
    for copies in groups {
        for variant in split_variants(color_groups, copies) {
            if !is_worth_sharing(color_groups, &variant) {
                continue;
            }
            let first = &variant.first;
            let (shape, origin) = library.add(&color_groups[first.cg], first.dr);
            placements.push(placement_entry(first.item, shape, &IDENTITY, origin));
            color_groups[first.cg].dr_counts[first.dr] = 0;
            for (copy, r, t) in &variant.others {
                let at = add(rotate(r, origin), *t);
                placements.push(placement_entry(copy.item, shape, r, at));
                color_groups[copy.cg].dr_counts[copy.dr] = 0;
            }
        }
    }
    if placements.is_empty() {
        return None;
    }
    placements.sort_unstable_by_key(|p| p.item);
    Some(Shared {
        library: library.into_color_group(),
        placements,
    })
}

/// Bucket the placed items by source shape, in dense item order. Items with
/// no triangles, or with more than one draw range, are left out.
fn group_copies<'a>(
    color_groups: &[ColorGroup],
    all_items: &[(u32, u16, u32)],
    sources: &'a [MergedPlacement],
) -> Vec<Vec<Copy<'a>>> {
    let by_id: FxHashMap<u32, &MergedPlacement> = sources.iter().map(|p| (p.id, p)).collect();
    let mut ranges_of: FxHashMap<u32, u32> = FxHashMap::default();
    for (id, ..) in all_items {
        *ranges_of.entry(*id).or_default() += 1;
    }
    let mut slot_of: FxHashMap<u32, usize> = FxHashMap::default();
    let mut groups: Vec<Vec<Copy>> = Vec::new();
    for (item, &(id, cg, dr)) in all_items.iter().enumerate() {
        let Some(&source) = by_id.get(&id) else {
            continue;
        };
        let (cg, dr) = (cg as usize, dr as usize);
        if ranges_of[&id] != 1 || color_groups[cg].dr_counts[dr] == 0 {
            continue;
        }
        let slot = *slot_of.entry(source.shape).or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        groups[slot].push(Copy {
            item: item as u32,
            cg,
            dr,
            source,
        });
    }
    groups.retain(|g| g.len() > 1);
    groups
}

/// Split one source shape's items by the triangles they really have.
fn split_variants<'a>(color_groups: &[ColorGroup], copies: Vec<Copy<'a>>) -> Vec<Variant<'a>> {
    let mut variants: Vec<Variant> = Vec::new();
    'copies: for copy in copies {
        for v in &mut variants {
            let (r, t) = relative(v.first.source, copy.source);
            if has_same_triangles(color_groups, &v.first, &copy, &r, t) {
                v.others.push((copy, r, t));
                continue 'copies;
            }
        }
        if variants.len() < MAX_VARIANTS {
            variants.push(Variant {
                first: copy,
                others: Vec::new(),
            });
        }
    }
    variants
}

/// Corner-by-corner comparison of `from` moved by `(r, t)` with `to`.
fn has_same_triangles(
    color_groups: &[ColorGroup],
    from: &Copy,
    to: &Copy,
    r: &Mat3,
    t: Vec3,
) -> bool {
    let (a, b) = (&color_groups[from.cg], &color_groups[to.cg]);
    let (ia, ib) = (a.range_indices(from.dr), b.range_indices(to.dr));
    ia.len() == ib.len()
        && ia.iter().zip(ib).all(|(&i, &j)| {
            let p = add(rotate(r, to_f64(a.positions[i as usize])), t);
            let q = to_f64(b.positions[j as usize]);
            let d = [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
            d[0] * d[0] + d[1] * d[1] + d[2] * d[2] <= MAX_COPY_ERROR_M * MAX_COPY_ERROR_M
        })
}

/// Whether one stored shape plus a placement per item is smaller than every
/// item keeping its own triangles. Judged by the uncompressed placement, which
/// is what the viewer holds in memory.
fn is_worth_sharing(color_groups: &[ColorGroup], v: &Variant) -> bool {
    let indices = color_groups[v.first.cg].range_indices(v.first.dr);
    let mut distinct = indices.to_vec();
    distinct.sort_unstable();
    distinct.dedup();
    let geometry = distinct.len() * VERTEX_BYTES + indices.len() * INDEX_BYTES;
    let copies = v.others.len() + 1;
    geometry * (copies - 1) > std::mem::size_of::<PlacementEntry>() * copies
}

/// The shape library while it is being filled.
#[derive(Default)]
struct Library {
    positions: Vec<[f32; 3]>,
    indices: Vec<u32>,
    dr_starts: Vec<u32>,
    dr_counts: Vec<u32>,
}

impl Library {
    /// Append one draw range's triangles around their box centre. Returns the
    /// shape's index and that centre.
    fn add(&mut self, cg: &ColorGroup, dr: usize) -> (u32, Vec3) {
        let indices = cg.range_indices(dr);
        let mut mn = [f64::INFINITY; 3];
        let mut mx = [f64::NEG_INFINITY; 3];
        for &i in indices {
            let p = to_f64(cg.positions[i as usize]);
            for k in 0..3 {
                mn[k] = mn[k].min(p[k]);
                mx[k] = mx[k].max(p[k]);
            }
        }
        let origin = [
            (mn[0] + mx[0]) / 2.0,
            (mn[1] + mx[1]) / 2.0,
            (mn[2] + mx[2]) / 2.0,
        ];
        let shape = self.dr_starts.len() as u32;
        self.dr_starts.push(self.indices.len() as u32);
        self.dr_counts.push(indices.len() as u32);
        let mut local_of: FxHashMap<u32, u32> = FxHashMap::default();
        for &i in indices {
            let local = *local_of.entry(i).or_insert_with(|| {
                let p = to_f64(cg.positions[i as usize]);
                self.positions.push(to_f32([
                    p[0] - origin[0],
                    p[1] - origin[1],
                    p[2] - origin[2],
                ]));
                self.positions.len() as u32 - 1
            });
            self.indices.push(local);
        }
        (shape, origin)
    }

    fn into_color_group(self) -> ColorGroup {
        let ids = (0..self.dr_starts.len() as u32).collect();
        ColorGroup::from_geometry(
            [1.0; 4],
            self.positions,
            self.indices,
            ids,
            self.dr_starts,
            self.dr_counts,
        )
    }
}

fn placement_entry(item: u32, shape: u32, r: &Mat3, at: Vec3) -> PlacementEntry {
    PlacementEntry {
        item,
        shape,
        rotation: quaternion_of(r),
        translation: to_f32(at),
    }
}

// ── Rigid motions ─────────────────────────────────────────────────────────────

const IDENTITY: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// The motion that takes item `a` to item `b`, given how the source shape was
/// moved to each: `b · a⁻¹`.
fn relative(a: &MergedPlacement, b: &MergedPlacement) -> (Mat3, Vec3) {
    let mut r = [[0.0; 3]; 3];
    for (row, out) in r.iter_mut().enumerate() {
        for (col, cell) in out.iter_mut().enumerate() {
            *cell = (0..3)
                .map(|k| b.rotation[row][k] * a.rotation[col][k])
                .sum();
        }
    }
    let moved = rotate(&r, a.translation);
    let t = [
        b.translation[0] - moved[0],
        b.translation[1] - moved[1],
        b.translation[2] - moved[2],
    ];
    (r, t)
}

fn rotate(r: &Mat3, p: Vec3) -> Vec3 {
    [
        r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2],
        r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2],
        r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2],
    ]
}

fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn to_f64(p: [f32; 3]) -> Vec3 {
    [p[0] as f64, p[1] as f64, p[2] as f64]
}

fn to_f32(p: Vec3) -> [f32; 3] {
    [p[0] as f32, p[1] as f32, p[2] as f32]
}

/// Rotation matrix (rows) → unit quaternion `x, y, z, w` with `w >= 0`. The
/// largest component is found first, which keeps the division well scaled.
fn quaternion_of(r: &Mat3) -> [f32; 4] {
    let trace = r[0][0] + r[1][1] + r[2][2];
    let mut q = if trace > 0.0 {
        [
            r[2][1] - r[1][2],
            r[0][2] - r[2][0],
            r[1][0] - r[0][1],
            1.0 + trace,
        ]
    } else {
        let i = (0..3)
            .max_by(|&a, &b| r[a][a].total_cmp(&r[b][b]))
            .unwrap_or(0);
        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
        let mut q = [0.0; 4];
        q[i] = 1.0 + r[i][i] - r[j][j] - r[k][k];
        q[j] = r[j][i] + r[i][j];
        q[k] = r[k][i] + r[i][k];
        q[3] = r[k][j] - r[j][k];
        q
    };
    let len = q.iter().map(|c| c * c).sum::<f64>().sqrt();
    let sign = if q[3] < 0.0 { -1.0 } else { 1.0 };
    for c in &mut q {
        *c *= sign / len;
    }
    if q[..3].iter().all(|c| c.abs() < NO_ROTATION_EPS) {
        return [0.0, 0.0, 0.0, 1.0];
    }
    [q[0] as f32, q[1] as f32, q[2] as f32, q[3] as f32]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rotate_q(q: [f32; 4], p: Vec3) -> Vec3 {
        let [x, y, z, w] = q.map(f64::from);
        let t = [
            2.0 * (y * p[2] - z * p[1]),
            2.0 * (z * p[0] - x * p[2]),
            2.0 * (x * p[1] - y * p[0]),
        ];
        [
            p[0] + w * t[0] + y * t[2] - z * t[1],
            p[1] + w * t[1] + z * t[0] - x * t[2],
            p[2] + w * t[2] + x * t[1] - y * t[0],
        ]
    }

    #[test]
    fn quaternion_rotates_like_its_matrix() {
        let (s, c) = 0.7f64.sin_cos();
        let cases: [Mat3; 6] = [
            IDENTITY,
            [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
            [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
            [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]],
            [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]],
            [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        ];
        for r in cases {
            let q = quaternion_of(&r);
            for p in [[1.0, 2.0, 3.0], [-4.0, 0.5, 2.0]] {
                let (a, b) = (rotate(&r, p), rotate_q(q, p));
                for k in 0..3 {
                    assert!((a[k] - b[k]).abs() < 1e-5, "{r:?}: {a:?} vs {b:?}");
                }
            }
        }
    }

    #[test]
    fn a_tiny_rotation_is_stored_as_none() {
        let e = 1e-9;
        let r = [[1.0, -e, 0.0], [e, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert_eq!(quaternion_of(&r), [0.0, 0.0, 0.0, 1.0]);
    }
}
