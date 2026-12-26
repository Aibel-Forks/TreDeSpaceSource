//! Finds items that are copies of each other by their triangles alone, for
//! importers whose source files do not say what repeats.
//!
//! A converter that builds the same shape twice builds its triangles in the
//! same order, so corner `n` of one copy is corner `n` of the other. The
//! distance of every corner from the mean corner does not change when a shape
//! is moved or turned: equal distances make two items candidates, and two of
//! the corners then give the turn between them. The result is only a proposal
//! — `share.rs` checks every copy corner by corner (which is also what tells a
//! mirrored copy from a turned one).

use rustc_hash::FxHashMap;

use crate::cook::{MergedNode, MergedPlacement};

/// How much a corner's distance from the mean may differ between copies, in
/// metres. Leaves room for f32 world coordinates, and is tight because the
/// file promises nothing here: with 1 mm, roof members that are merely almost
/// alike come out as copies and are drawn up to 2 mm off.
const DISTANCE_TOLERANCE_M: f64 = 0.0002;
/// Cell size of the lookup by distance. At least the tolerance, so that copies
/// are never more than one cell apart.
const CELL_M: f64 = 0.004;
/// A copy whose corners all lie this close to the first item's, once moved, is
/// taken as not turned at all: the viewer can then skip the rotation.
const UNTURNED_TOLERANCE_M: f64 = 0.0001;
/// A shape thinner than this in every direction across its longest extent has
/// no usable turn.
const MIN_WIDTH_M: f64 = 1e-4;

type Vec3 = [f64; 3];
type Mat3 = [Vec3; 3];

/// The first item of a shape, that later ones are compared with.
struct Shape<'a> {
    first: Corners<'a>,
    /// The two corners its frame is built on.
    axis: usize,
    side: usize,
    rotation: Mat3,
}

/// The triangle corners of one item, in order.
struct Corners<'a> {
    positions: &'a [[f32; 3]],
    indices: &'a [u32],
    mean: Vec3,
}

/// Every item with triangles as a placement of some shape. Items with the same
/// `shape` have the same triangles, moved and turned; most shapes of an
/// ordinary model have one item only.
pub fn find_copies(nodes: &[MergedNode]) -> Vec<MergedPlacement> {
    let mut shapes: Vec<Shape> = Vec::new();
    let mut cells: FxHashMap<(usize, i64, i64), Vec<u32>> = FxHashMap::default();
    let mut placements = Vec::new();
    for node in nodes {
        for range in &node.draw_ranges {
            let start = range.index_start as usize;
            let Some(item) = node
                .indices
                .get(start..start + range.index_count as usize)
                .and_then(|indices| Corners::new(&node.positions, indices))
            else {
                continue;
            };
            let count = item.indices.len();
            let cell = |n: usize| (item.distance(n) / CELL_M).floor() as i64;
            let (a, b) = (cell(0), cell(count / 2));
            let known = (a - 1..=a + 1)
                .flat_map(|a| (b - 1..=b + 1).map(move |b| (count, a, b)))
                .filter_map(|key| cells.get(&key))
                .flatten()
                .find_map(|&s| Some((s, shapes[s as usize].turn_of(&item)?)));
            let mean = item.mean;
            let (shape, rotation) = match known {
                Some(found) => found,
                None => {
                    let Some(shape) = Shape::new(item) else {
                        continue;
                    };
                    let rotation = shape.rotation;
                    let index = shapes.len() as u32;
                    shapes.push(shape);
                    cells.entry((count, a, b)).or_default().push(index);
                    (index, rotation)
                }
            };
            placements.push(MergedPlacement {
                id: range.id,
                shape,
                rotation,
                translation: mean,
            });
        }
    }
    placements
}

impl<'a> Shape<'a> {
    /// `None` for a shape without width, which has no turn.
    fn new(first: Corners<'a>) -> Option<Shape<'a>> {
        let axis = first.farthest(|p| dot(p, p))?;
        let along = first.offset(axis);
        let side = first.farthest(|p| {
            let c = cross(along, p);
            dot(c, c)
        })?;
        let rotation = first.frame(axis, side)?;
        Some(Shape {
            first,
            axis,
            side,
            rotation,
        })
    }

    /// How `item` is turned if its corners are as far from their mean as this
    /// shape's are.
    fn turn_of(&self, item: &Corners) -> Option<Mat3> {
        let count = item.indices.len();
        let is_alike = (0..count)
            .all(|n| (self.first.distance(n) - item.distance(n)).abs() <= DISTANCE_TOLERANCE_M);
        if !is_alike {
            return None;
        }
        let is_unturned = (0..count).all(|n| {
            let (p, q) = (self.first.offset(n), item.offset(n));
            let d = [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
            dot(d, d) <= UNTURNED_TOLERANCE_M * UNTURNED_TOLERANCE_M
        });
        if is_unturned {
            return Some(self.rotation);
        }
        item.frame(self.axis, self.side)
    }
}

impl<'a> Corners<'a> {
    /// `None` without a triangle or with an index out of range.
    fn new(positions: &'a [[f32; 3]], indices: &'a [u32]) -> Option<Corners<'a>> {
        if indices.len() < 3 {
            return None;
        }
        let mut sum = [0.0f64; 3];
        for &i in indices {
            for (total, v) in sum.iter_mut().zip(positions.get(i as usize)?) {
                *total += *v as f64;
            }
        }
        Some(Corners {
            positions,
            indices,
            mean: sum.map(|v| v / indices.len() as f64),
        })
    }

    /// Corner `n`, seen from the mean corner.
    fn offset(&self, n: usize) -> Vec3 {
        let p = self.positions[self.indices[n] as usize];
        [0, 1, 2].map(|k| p[k] as f64 - self.mean[k])
    }

    fn distance(&self, n: usize) -> f64 {
        let p = self.offset(n);
        dot(p, p).sqrt()
    }

    /// The first corner that `measure` rates highest.
    fn farthest(&self, measure: impl Fn(Vec3) -> f64) -> Option<usize> {
        let mut best = None;
        let mut most = 0.0;
        for n in 0..self.indices.len() {
            let size = measure(self.offset(n));
            if size > most {
                (best, most) = (Some(n), size);
            }
        }
        best
    }

    /// The right-handed frame with its first axis towards corner `axis` and
    /// corner `side` in the plane of the first two, as matrix columns.
    fn frame(&self, axis: usize, side: usize) -> Option<Mat3> {
        let along = self.offset(axis);
        let length = dot(along, along).sqrt();
        let x = along.map(|v| v / length);
        let normal = cross(x, self.offset(side));
        let width = dot(normal, normal).sqrt();
        if !length.is_finite() || !width.is_finite() || length == 0.0 || width < MIN_WIDTH_M {
            return None;
        }
        let z = normal.map(|v| v / width);
        let y = cross(z, x);
        Some([0, 1, 2].map(|k| [x[k], y[k], z[k]]))
    }
}

fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cook::MergedRange;

    /// A lopsided wedge: no turn or mirroring maps it onto itself.
    const SHAPE: [Vec3; 5] = [
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.1],
        [0.3, 1.0, 0.0],
        [0.0, 0.2, 0.6],
        [1.1, 0.7, 0.4],
    ];
    const TRIANGLES: [u32; 12] = [0, 2, 1, 0, 1, 3, 1, 2, 4, 3, 4, 2];
    const QUARTER_TURN: Mat3 = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    const UNTURNED: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    fn moved(r: &Mat3, t: Vec3) -> Vec<[f32; 3]> {
        SHAPE
            .iter()
            .map(|p| [0, 1, 2].map(|k| (dot(r[k], *p) + t[k]) as f32))
            .collect()
    }

    /// One item per vertex list, with the ids 1, 2, …
    fn node(items: &[Vec<[f32; 3]>]) -> MergedNode {
        let mut node = MergedNode {
            base_color: [1.0; 4],
            positions: Vec::new(),
            indices: Vec::new(),
            draw_ranges: Vec::new(),
        };
        for (i, positions) in items.iter().enumerate() {
            node.draw_ranges.push(MergedRange {
                id: i as u32 + 1,
                index_start: node.indices.len() as u32,
                index_count: TRIANGLES.len() as u32,
            });
            let base = node.positions.len() as u32;
            node.indices.extend(TRIANGLES.map(|t| t + base));
            node.positions.extend(positions);
        }
        node
    }

    /// The largest distance between `b`'s corners and `a`'s, moved the way the
    /// two placements say.
    fn error(a: &MergedPlacement, b: &MergedPlacement, from: &[[f32; 3]], to: &[[f32; 3]]) -> f64 {
        from.iter()
            .zip(to)
            .map(|(p, q)| {
                let p = [0, 1, 2].map(|k| p[k] as f64 - a.translation[k]);
                let local = [0, 1, 2].map(|c| (0..3).map(|k| a.rotation[k][c] * p[k]).sum::<f64>());
                let d =
                    [0, 1, 2].map(|k| dot(b.rotation[k], local) + b.translation[k] - q[k] as f64);
                dot(d, d).sqrt()
            })
            .fold(0.0, f64::max)
    }

    #[test]
    fn a_turned_and_a_moved_copy_are_placed_where_they_are() {
        let items = [
            moved(&UNTURNED, [100.0, 200.0, 5.0]),
            moved(&QUARTER_TURN, [-40.0, 7.0, 0.0]),
            moved(&UNTURNED, [101.3, 200.0, 5.0]),
        ];
        // colours do not matter
        let nodes = [node(&items[..1]), node(&items[1..])];
        let found = find_copies(&nodes);
        assert_eq!(found.iter().map(|p| p.shape).collect::<Vec<_>>(), [0, 0, 0]);
        for (placed, positions) in found.iter().zip(&items) {
            assert!(error(&found[0], placed, &items[0], positions) < 1e-4);
        }
        assert_eq!(found[0].rotation, found[2].rotation, "not turned at all");
    }

    #[test]
    fn another_size_is_another_shape() {
        let mut longer = moved(&UNTURNED, [0.0; 3]);
        longer[1][0] += 0.01;
        let found = find_copies(&[node(&[moved(&UNTURNED, [9.0; 3]), longer])]);
        assert_eq!((found[0].shape, found[1].shape), (0, 1));
    }

    #[test]
    fn copies_on_either_side_of_a_cell_border_still_meet() {
        // the first corner's distance sweeps over a whole cell and more
        for step in 0..150 {
            let mut first = moved(&UNTURNED, [0.0; 3]);
            first[0][0] -= step as f32 * 4e-5;
            let mut other = first.clone();
            other[0][0] -= 1e-4;
            let found = find_copies(&[node(&[first, other])]);
            assert_eq!(found[1].shape, 0, "step {step}");
        }
    }

    #[test]
    fn items_without_width_or_triangles_are_left_out() {
        let line = SHAPE.map(|p| [p[0] as f32, 0.0, 0.0]).to_vec();
        let mut model = node(&[line, moved(&UNTURNED, [0.0; 3])]);
        model.draw_ranges.push(MergedRange {
            id: 3,
            index_start: 0,
            index_count: 0,
        });
        model.draw_ranges.push(MergedRange {
            id: 4,
            index_start: 20,
            index_count: 12,
        });
        let found = find_copies(&[model]);
        assert_eq!(found.iter().map(|p| p.id).collect::<Vec<_>>(), [2]);
    }
}
