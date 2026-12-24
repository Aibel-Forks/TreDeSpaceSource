//! Finds items that are copies of each other before they are baked to world
//! space, for the cooker's item-level instancing.
//!
//! The file already says what repeats: every fragment names the geometry
//! record it draws and how it is placed. Two items are copies when their parts
//! use the same records in the same order and sit the same way relative to
//! each other. No vertices are compared here — the cooker checks every copy
//! against the shape it would share, corner by corner, and keeps an item's own
//! triangles when they do not match.
//!
//! Copies also have to be welded alike. The weld grid is fixed in the world, so
//! the same part at two places can lose different vertices, and a small part
//! can disappear at one of them. All copies therefore keep the vertices and
//! triangles that survived in the one that came out best of the first few, and
//! only the positions are their own.

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use glam::{DMat3, DQuat, DVec3};

use crate::geometry::AuxPrim;
use crate::glb::{GlbOptions, MeshPart, PartPositions, PartTopology, MODE_TRIANGLES};

/// Parts of two copies may sit this much apart, in metres.
const POSITION_TOLERANCE_M: f64 = 0.0005;
/// Largest difference between two rotation matrices' entries, or relative
/// difference between two scales, still taken as the same.
const ROTATION_TOLERANCE: f64 = 1e-4;
const SCALE_TOLERANCE: f64 = 1e-5;
/// Sizes of parametric parts are compared in these steps, in metres.
const SIZE_STEP_M: f64 = 1e-4;
/// How far a stored axis pair may be from orthonormal.
const FRAME_TOLERANCE: f64 = 1e-3;
/// Different arrangements of the same records remembered. An item that fits
/// none of them after that is kept as it is.
const MAX_ARRANGEMENTS: usize = 64;
/// Copies that are welded to find the one that keeps most triangles.
const WELD_SAMPLES: usize = 4;
/// Marks a part that belongs to no repeated item.
const NONE: u32 = u32::MAX;

/// Where a repeated item sits: `world = rotation · shape + translation`, in
/// the file's own Z-up axes and output units (metres). Only the motion from one
/// copy to another is meaningful, the shape's own origin is arbitrary.
#[derive(Clone, Copy, Debug)]
pub struct ItemPlacement {
    pub id: u32,
    pub shape: u32,
    /// Row-major.
    pub rotation: [[f64; 3]; 3],
    pub translation: [f64; 3],
}

/// What a part draws, whatever its position.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Geometry {
    /// A mesh record: the addresses of its shared vertex and index lists.
    Record(usize, usize),
    Disc(i64),
    /// Radius and signed length along the axis.
    Tube(i64, i64),
    /// A placeholder box, by its corners.
    Boxed([i64; 6]),
}

/// A part split into geometry and motion.
struct Placed {
    geometry: Geometry,
    rotation: DMat3,
    scale: f64,
    translation: DVec3,
}

/// The parts of one item in one colour: a run of its colour's part list.
#[derive(Clone, Copy)]
struct Run {
    colour: usize,
    start: usize,
    len: usize,
}

/// The repeated items of one model.
#[derive(Default)]
pub(crate) struct Repeats {
    pub(crate) placements: Vec<ItemPlacement>,
    /// Per part: its shape and its place in the shape, or [`NONE`].
    member_of: Vec<(u32, u32)>,
    shapes: Vec<Shape>,
}

/// What the copies of one shape have in common.
struct Shape {
    /// The parts of its first [`WELD_SAMPLES`] items, item after item.
    samples: Vec<usize>,
    parts_per_item: usize,
    /// The welded form of the parts, made when it is first needed. Empty when
    /// none of the samples has a triangle left; the items are then welded one
    /// by one, so that none is lost.
    topology: OnceLock<Vec<PartTopology>>,
}

impl Shape {
    fn weld(&self, parts: &[MeshPart], o: &GlbOptions) -> Vec<PartTopology> {
        let mut best = (0, Vec::new());
        for item in self.samples.chunks(self.parts_per_item) {
            let welded: Vec<PartTopology> = item
                .iter()
                .map(|&pi| PartTopology::of(&parts[pi], o))
                .collect();
            let size: usize = welded.iter().map(PartTopology::index_count).sum();
            if size > best.0 {
                best = (size, welded);
            }
        }
        best.1
    }
}

impl Repeats {
    /// Find the copies among `buckets`: per colour, `(item id, part index)`
    /// with an item's parts adjacent.
    pub(crate) fn find(parts: &[MeshPart], buckets: &[&[(u32, usize)]], o: &GlbOptions) -> Repeats {
        let unit = o.unit_scale as f64;
        let runs = single_colour_runs(buckets);
        let place = |run: &Run, out: &mut Vec<Placed>| -> bool {
            out.clear();
            for &(_, pi) in &buckets[run.colour][run.start..run.start + run.len] {
                match placed(&parts[pi], unit) {
                    Some(p) => out.push(p),
                    None => return false,
                }
            }
            true
        };

        let mut shapes: Vec<(Run, u32)> = Vec::new();
        let mut candidates: HashMap<Vec<Geometry>, Vec<u32>> = HashMap::new();
        let mut found: Vec<(u32, Run, ItemPlacement)> = Vec::new();
        let (mut item, mut first) = (Vec::new(), Vec::new());
        for run in &runs {
            if !place(run, &mut item) {
                continue;
            }
            let key: Vec<Geometry> = item.iter().map(|p| p.geometry).collect();
            let known = candidates.entry(key).or_default();
            let same = known.iter().copied().find(|&s| {
                place(&shapes[s as usize].0, &mut first) && is_same_arrangement(&first, &item, unit)
            });
            let shape = match same {
                Some(s) => s,
                None if known.len() < MAX_ARRANGEMENTS => {
                    known.push(shapes.len() as u32);
                    shapes.push((*run, 0));
                    shapes.len() as u32 - 1
                }
                None => continue,
            };
            shapes[shape as usize].1 += 1;
            let id = buckets[run.colour][run.start].0;
            found.push((shape, *run, placement(id, shape, &item[0], unit)));
        }

        // Only shapes used more than once are kept, renumbered.
        let mut out = Repeats {
            member_of: vec![(NONE, 0); parts.len()],
            ..Repeats::default()
        };
        let mut new_index = vec![NONE; shapes.len()];
        for (shape, run, mut at) in found {
            if shapes[shape as usize].1 < 2 {
                continue;
            }
            let members = &buckets[run.colour][run.start..run.start + run.len];
            if new_index[shape as usize] == NONE {
                new_index[shape as usize] = out.shapes.len() as u32;
                out.shapes.push(Shape {
                    samples: Vec::new(),
                    parts_per_item: run.len,
                    topology: OnceLock::new(),
                });
            }
            at.shape = new_index[shape as usize];
            let samples = &mut out.shapes[at.shape as usize].samples;
            if samples.len() < WELD_SAMPLES * run.len {
                samples.extend(members.iter().map(|&(_, pi)| pi));
            }
            for (k, &(_, pi)) in members.iter().enumerate() {
                out.member_of[pi] = (at.shape, k as u32);
            }
            out.placements.push(at);
        }
        out
    }

    /// The welded form part `pi` shares with its copies; `None` for a part
    /// that is welded on its own.
    pub(crate) fn topology(
        &self,
        parts: &[MeshPart],
        pi: usize,
        o: &GlbOptions,
    ) -> Option<&PartTopology> {
        let &(shape, k) = self.member_of.get(pi).filter(|m| m.0 != NONE)?;
        let shape = &self.shapes[shape as usize];
        let welded = shape.topology.get_or_init(|| shape.weld(parts, o));
        welded.get(k as usize)
    }
}

/// Every item that is drawn in a single colour, as its run of parts.
fn single_colour_runs(buckets: &[&[(u32, usize)]]) -> Vec<Run> {
    let mut runs = Vec::new();
    let mut runs_of: HashMap<u32, u32> = HashMap::new();
    for (colour, bucket) in buckets.iter().enumerate() {
        let mut start = 0;
        for same_item in bucket.chunk_by(|a, b| a.0 == b.0) {
            let len = same_item.len();
            *runs_of.entry(same_item[0].0).or_default() += 1;
            runs.push(Run { colour, start, len });
            start += len;
        }
    }
    runs.retain(|r| runs_of[&buckets[r.colour][r.start].0] == 1);
    runs
}

/// Split a part into geometry and motion; `None` when it is only known in
/// world space. `unit` is metres per model unit.
fn placed(part: &MeshPart, unit: f64) -> Option<Placed> {
    if part.mode != MODE_TRIANGLES {
        return None;
    }
    let size = |v: f64| (v * unit / SIZE_STEP_M).round() as i64;
    let record = |proto: &Arc<Vec<[f32; 3]>>| {
        Geometry::Record(
            Arc::as_ptr(proto) as usize,
            Arc::as_ptr(&part.indices) as usize,
        )
    };
    let moved = |geometry, t: &[f64; 3]| Placed {
        geometry,
        rotation: DMat3::IDENTITY,
        scale: 1.0,
        translation: DVec3::from_array(*t),
    };
    match &part.positions {
        PartPositions::Instanced { proto, t } => Some(moved(record(proto), t)),
        PartPositions::Placed { proto, q, s, t } => {
            let q = DQuat::from_array(*q);
            ((q.length_squared() - 1.0).abs() < FRAME_TOLERANCE).then(|| Placed {
                rotation: DMat3::from_quat(q.normalize()),
                scale: *s,
                ..moved(record(proto), t)
            })
        }
        PartPositions::Aux { prim, t } => {
            let (u, v) = match prim {
                AuxPrim::Disc { u, v, .. } | AuxPrim::Cyl { u, v, .. } => (u, v),
            };
            let rotation = frame(u, v)?;
            let geometry = match prim {
                AuxPrim::Disc { r, .. } => Geometry::Disc(size(*r as f64)),
                AuxPrim::Cyl { origin, r, .. } => {
                    let end = rotation.transpose() * to_f64(origin);
                    if end.truncate().length() * unit > POSITION_TOLERANCE_M {
                        return None; // a slanted tube: not described by its length
                    }
                    Geometry::Tube(size(*r as f64), size(end.z))
                }
            };
            Some(Placed {
                rotation,
                ..moved(geometry, t)
            })
        }
        PartPositions::Boxed { mn, mx, t, .. } => {
            let corner = |k: usize| size((if k < 3 { mn[k] } else { mx[k - 3] }) as f64);
            Some(moved(Geometry::Boxed(std::array::from_fn(corner)), t))
        }
        PartPositions::Owned(_) | PartPositions::Cyl { .. } | PartPositions::Cross { .. } => None,
    }
}

/// The rotation whose axes are `u`, `v` and `u × v`; `None` unless `u` and
/// `v` are orthonormal.
fn frame(u: &[f32; 3], v: &[f32; 3]) -> Option<DMat3> {
    let (u, v) = (to_f64(u), to_f64(v));
    let is_unit = |a: DVec3| (a.length_squared() - 1.0).abs() < FRAME_TOLERANCE;
    if !is_unit(u) || !is_unit(v) || u.dot(v).abs() > FRAME_TOLERANCE {
        return None;
    }
    let u = u.normalize();
    let v = (v - u * u.dot(v)).normalize();
    Some(DMat3::from_cols(u, v, u.cross(v)))
}

/// Whether the parts of `b` sit relative to `b`'s first part as those of `a`
/// do to `a`'s. The geometry is known to be the same.
fn is_same_arrangement(a: &[Placed], b: &[Placed], unit: f64) -> bool {
    let (a0, b0) = (&a[0], &b[0]);
    a.iter().zip(b).all(|(p, q)| {
        let turned = (a0.rotation.transpose() * p.rotation)
            .abs_diff_eq(b0.rotation.transpose() * q.rotation, ROTATION_TOLERANCE);
        let offset = |first: &Placed, part: &Placed| {
            first.rotation.transpose() * (part.translation - first.translation)
        };
        turned
            && (p.scale - q.scale).abs() <= SCALE_TOLERANCE * p.scale.abs()
            && offset(a0, p).distance(offset(b0, q)) * unit <= POSITION_TOLERANCE_M
    })
}

fn placement(id: u32, shape: u32, first: &Placed, unit: f64) -> ItemPlacement {
    ItemPlacement {
        id,
        shape,
        rotation: first.rotation.transpose().to_cols_array_2d(),
        translation: (first.translation * unit).to_array(),
    }
}

fn to_f64(p: &[f32; 3]) -> DVec3 {
    DVec3::new(p[0] as f64, p[1] as f64, p[2] as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part(positions: PartPositions, indices: &Arc<Vec<u32>>) -> MeshPart {
        MeshPart {
            name: String::new(),
            positions,
            indices: indices.clone(),
            mode: MODE_TRIANGLES,
            color: [1.0; 4],
            path: Vec::new(),
        }
    }

    fn turned(proto: &Arc<Vec<[f32; 3]>>, degrees: f64, t: [f64; 3]) -> PartPositions {
        PartPositions::Placed {
            proto: proto.clone(),
            q: DQuat::from_rotation_z(degrees.to_radians()).to_array(),
            s: 1.0,
            t,
        }
    }

    /// Items 1 and 2 are one assembly at two places, 2 turned by 90°. In item
    /// 3 the second part has moved, item 4 has only one of the parts, and item
    /// 5 is 1 again but spread over two colours.
    #[test]
    fn copies_need_the_same_records_and_the_same_arrangement() {
        let a = Arc::new(vec![[0.0f32; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
        let b = Arc::new(vec![[0.0f32; 3], [2.0, 0.0, 0.0], [0.0, 3.0, 0.0]]);
        let indices = Arc::new(vec![0u32, 1, 2]);
        let parts: Vec<MeshPart> = [
            turned(&a, 0.0, [0.0, 0.0, 0.0]),
            turned(&b, 0.0, [5.0, 0.0, 0.0]),
            turned(&a, 90.0, [100.0, 0.0, 0.0]),
            turned(&b, 90.0, [100.0, 5.0, 0.0]),
            turned(&a, 0.0, [0.0, 50.0, 0.0]),
            turned(&b, 0.0, [5.1, 50.0, 0.0]),
            turned(&a, 0.0, [0.0, 80.0, 0.0]),
            turned(&a, 0.0, [0.0, 90.0, 0.0]),
            turned(&b, 0.0, [5.0, 90.0, 0.0]),
        ]
        .into_iter()
        .map(|p| part(p, &indices))
        .collect();
        let red = [
            (1, 0),
            (1, 1),
            (2, 2),
            (2, 3),
            (3, 4),
            (3, 5),
            (4, 6),
            (5, 7),
        ];
        let blue = [(5, 8)];
        let r = Repeats::find(&parts, &[&red, &blue], &GlbOptions::default());

        let ids: Vec<(u32, u32)> = r.placements.iter().map(|p| (p.id, p.shape)).collect();
        assert_eq!(ids, [(1, 0), (2, 0)]);
        let p = &r.placements[1];
        assert_eq!(p.translation, [100.0, 0.0, 0.0]);
        assert!(
            (p.rotation[1][0] - 1.0).abs() < 1e-12,
            "row 1 turns x into y"
        );
        let o = GlbOptions::default();
        assert!(r.topology(&parts, 3, &o).is_some());
        assert!(r.topology(&parts, 5, &o).is_none());
    }

    /// The first copy lies across the weld grid so that it collapses, the
    /// second does not: both keep the second one's triangle.
    #[test]
    fn a_copy_that_collapses_does_not_take_the_others_with_it() {
        let speck = Arc::new(vec![
            [0.0f32; 3],
            [0.006, 0.0, 0.0],
            [0.0, 0.006, 0.0],
            [0.0, 0.0, 0.006],
        ]);
        let indices = Arc::new(vec![0u32, 1, 2, 0, 2, 3]);
        let o = GlbOptions {
            share_repeats: true,
            meshopt_threshold: 1.0,
            ..GlbOptions::default()
        };
        let model = |places: &[f64]| {
            let parts: Vec<MeshPart> = places
                .iter()
                .map(|&at| part(turned(&speck, 0.0, [at; 3]), &indices))
                .collect();
            let items: Vec<(u32, usize)> = (0..parts.len()).map(|i| (i as u32 + 1, i)).collect();
            crate::glb::build_merged(&parts, &items, &[], &o).0
        };
        // -0.003 .. 0.003 is one cell of the 1 cm grid, 0.001 .. 0.007 is two
        assert!(model(&[-0.003]).nodes.is_empty());
        let counts = |places: &[f64]| -> Vec<u32> {
            let ranges = &model(places).nodes[0].draw_ranges;
            ranges.iter().map(|r| r.2).collect()
        };
        assert_eq!(counts(&[-0.003, 0.001]), [6, 6]);
        assert!(model(&[-0.003, -0.003]).nodes.is_empty());
    }

    /// Two tubes of one size at different angles are the same shape.
    #[test]
    fn parametric_parts_match_when_turned() {
        let tube = |u, v, origin, t| PartPositions::Aux {
            prim: AuxPrim::Cyl {
                origin,
                u,
                v,
                r: 0.1,
            },
            t,
        };
        let (x, y, z) = ([1.0f32, 0.0, 0.0], [0.0f32, 1.0, 0.0], [0.0f32, 0.0, 1.0]);
        let indices = crate::convert::aux_tube_idx();
        let parts = [
            part(tube(x, y, [0.0, 0.0, 2.0], [0.0; 3]), &indices),
            part(tube(y, z, [2.0, 0.0, 0.0], [9.0, 0.0, 0.0]), &indices),
            part(tube(y, z, [2.5, 0.0, 0.0], [9.0, 5.0, 0.0]), &indices),
        ];
        let items = [(1, 0), (2, 1), (3, 2)];
        let r = Repeats::find(&parts, &[&items], &GlbOptions::default());

        let ids: Vec<u32> = r.placements.iter().map(|p| p.id).collect();
        assert_eq!(ids, [1, 2]);
    }
}
