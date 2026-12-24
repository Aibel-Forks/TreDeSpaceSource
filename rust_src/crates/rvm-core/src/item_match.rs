//! Whole-item repeat detection: which items are the same shape in another
//! place, found from the RVM source parameters before anything is tessellated.
//!
//! Every item is reduced to an ordered list of *control points* in world space:
//! a handful per parametric primitive (box corners, ring points, …), every
//! vertex for a facet group. The points define the surface completely, so two
//! items with the same structure are the same shape exactly when one rigid move
//! (rotation + translation, no mirroring) carries every point of the first to
//! within the tolerance of the matching point of the second. Scale differences
//! show up in the points and therefore never match.
//!
//! The matcher prefers a miss over a wrong hit: points are only paired in file
//! order, so a copy that lists its vertices or primitives in another order is
//! reported as a new shape (see [`NewShapeReason`]).
//!
//! Nothing in the import uses this yet. It feeds the instancing report
//! (`rvm-wasm/examples/instance_report`) through [`crate::convert_cooked_observed`].

use std::collections::BTreeSet;
use std::f64::consts::TAU;

use rustc_hash::FxHashMap;

use crate::geometry::GeometryShape;
use crate::linalg::{Mat3x4d, Mat3x4f, Vec3d};

type Point = [f64; 3];
type Rotation = [[f64; 3]; 3];

/// Points placed on each circle of a round primitive: enough to pin its plane,
/// centre, radii and start angle.
const RING_POINTS: usize = 4;

/// Sweeps of the Jacobi eigen solver; 4×4 matrices converge in a handful.
const JACOBI_SWEEPS: usize = 32;

/// One source primitive of an item: its shape and its local → world matrix.
#[derive(Clone, Copy)]
pub struct ItemPart<'a> {
    pub shape: &'a GeometryShape,
    pub transform: &'a Mat3x4f,
}

/// The rigid move that carries a shape's representative item onto this one:
/// `world = rotation * representative + translation` (rows of `rotation`).
#[derive(Clone, Copy, Debug)]
pub struct Placement {
    pub rotation: Rotation,
    pub translation: Point,
}

impl Placement {
    const IDENTITY: Placement = Placement {
        rotation: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        translation: [0.0; 3],
    };

    pub fn apply(&self, p: Point) -> Point {
        add(rotate(&self.rotation, p), self.translation)
    }
}

/// Why an item started a new shape instead of joining a known one. The three
/// near misses compare with shapes seen EARLIER, so of a mirrored pair only the
/// second item is counted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NewShapeReason {
    /// Nothing seen so far resembles it.
    Unique,
    /// Fits a known shape only when mirrored.
    Mirrored,
    /// Same structure and the same distances from the centre, but no rigid
    /// move brings every point within the tolerance.
    FitFailed,
    /// Facets only: the same distances from the centre in another vertex
    /// order, mirrored or not. The most a search for the vertex pairing could
    /// still win back.
    Reordered,
}

/// What [`ItemMatcher::place`] found for one item.
#[derive(Clone, Copy, Debug)]
pub struct ItemMatch {
    /// Index of the shape, counted from 0 in order of first appearance.
    pub shape: u32,
    /// `None` when the item repeats a known shape.
    pub new_shape: Option<NewShapeReason>,
    pub placement: Placement,
    /// Largest distance between paired control points, in world units.
    pub max_error: f64,
}

/// The item every later copy is compared with. Points are relative to their
/// centroid, where f32 keeps them well below any useful tolerance.
struct Representative {
    centroid: Point,
    points: Box<[[f32; 3]]>,
}

/// Finds repeated items one at a time; see the module docs for what counts as
/// a repeat.
pub struct ItemMatcher {
    tolerance: f64,
    representatives: Vec<Representative>,
    /// Structure → representatives with it, ordered by [`spread_key`].
    by_structure: FxHashMap<Box<[u32]>, BTreeSet<(u64, u32)>>,
    /// Facet items by (points, polygons), whatever their contour layout.
    facets: FxHashMap<(u32, u32), BTreeSet<(u64, u32)>>,
}

/// An item reduced to what matching needs.
struct ItemKey {
    /// Primitive kinds, and for facet groups every polygon / contour / vertex
    /// count: equal structures pair their points one to one.
    structure: Vec<u32>,
    centroid: Point,
    /// Control points relative to `centroid`.
    points: Vec<Point>,
    /// Root mean square distance from the centroid.
    spread: f64,
    polygons: u32,
}

impl ItemMatcher {
    /// `tolerance` is the largest distance, in world units (metres), a control
    /// point of a repeat may be off from the shape it is said to repeat.
    pub fn new(tolerance: f64) -> Self {
        ItemMatcher {
            tolerance,
            representatives: Vec::new(),
            by_structure: FxHashMap::default(),
            facets: FxHashMap::default(),
        }
    }

    /// Match one item against every shape seen so far, adding it as a new shape
    /// when none fits. `None` when the item has no usable points (no parts, or
    /// non-finite coordinates).
    pub fn place(&mut self, parts: &[ItemPart]) -> Option<ItemMatch> {
        let key = ItemKey::new(parts)?;

        let mut reason = NewShapeReason::Unique;
        if let Some(known) = self.by_structure.get(key.structure.as_slice()) {
            for shape in within(known, key.spread, self.tolerance) {
                let rep = &self.representatives[shape as usize];
                if !self.same_distances(rep, &key) {
                    continue;
                }
                if let Some((rotation, max_error)) = self.fit(rep, &key, 1.0) {
                    let translation = sub(key.centroid, rotate(&rotation, rep.centroid));
                    return Some(ItemMatch {
                        shape,
                        new_shape: None,
                        placement: Placement {
                            rotation,
                            translation,
                        },
                        max_error,
                    });
                }
                if self.fit(rep, &key, -1.0).is_some() {
                    reason = NewShapeReason::Mirrored;
                } else if reason == NewShapeReason::Unique {
                    reason = NewShapeReason::FitFailed;
                }
            }
        }
        if reason == NewShapeReason::Unique && self.is_reordered(&key) {
            reason = NewShapeReason::Reordered;
        }

        Some(ItemMatch {
            shape: self.add(key),
            new_shape: Some(reason),
            placement: Placement::IDENTITY,
            max_error: 0.0,
        })
    }

    fn add(&mut self, key: ItemKey) -> u32 {
        let shape = self.representatives.len() as u32;
        let entry = (spread_key(key.spread), shape);
        if key.polygons > 0 {
            self.facets
                .entry((key.points.len() as u32, key.polygons))
                .or_default()
                .insert(entry);
        }
        self.by_structure
            .entry(key.structure.into_boxed_slice())
            .or_default()
            .insert(entry);
        self.representatives.push(Representative {
            centroid: key.centroid,
            points: key.points.iter().map(|p| p.map(|v| v as f32)).collect(),
        });
        shape
    }

    /// Cheap rejection before the fit: a rigid move about the centroid keeps
    /// every point's distance from it.
    fn same_distances(&self, rep: &Representative, key: &ItemKey) -> bool {
        rep.points
            .iter()
            .zip(&key.points)
            .all(|(a, b)| (length(widen(*a)) - length(*b)).abs() <= self.tolerance)
    }

    /// The best rotation of `rep` onto the item and its worst point error, or
    /// `None` when a point stays outside the tolerance. `handedness` -1 mirrors
    /// the representative first.
    fn fit(&self, rep: &Representative, key: &ItemKey, handedness: f64) -> Option<(Rotation, f64)> {
        let source = || rep.points.iter().map(|p| scale(widen(*p), handedness));
        let rotation = best_rotation(source().zip(key.points.iter().copied()));
        let mut worst: f64 = 0.0;
        for (a, b) in source().zip(&key.points) {
            worst = worst.max(length(sub(rotate(&rotation, a), *b)));
            if worst > self.tolerance {
                return None;
            }
        }
        Some((rotation, worst))
    }

    fn is_reordered(&self, key: &ItemKey) -> bool {
        let Some(known) = self.facets.get(&(key.points.len() as u32, key.polygons)) else {
            return false;
        };
        let mut candidates = within(known, key.spread, self.tolerance).peekable();
        if candidates.peek().is_none() {
            return false;
        }
        let own = sorted_distances(key.points.iter().copied());
        candidates.any(|shape| {
            let rep = &self.representatives[shape as usize];
            let other = sorted_distances(rep.points.iter().map(|p| widen(*p)));
            own.iter()
                .zip(&other)
                .all(|(a, b)| (a - b).abs() <= self.tolerance)
        })
    }
}

impl ItemKey {
    fn new(parts: &[ItemPart]) -> Option<ItemKey> {
        let mut structure = Vec::with_capacity(parts.len());
        let mut points: Vec<Point> = Vec::new();
        let mut polygons = 0u32;
        for part in parts {
            structure.push(part.shape.kind() as u32);
            if let GeometryShape::FacetGroup { polygons: polys } = part.shape {
                polygons += polys.len() as u32;
                structure.push(polys.len() as u32);
                for poly in polys {
                    structure.push(poly.contours.len() as u32);
                    structure.extend(poly.contours.iter().map(|c| c.vertices.len() as u32 / 3));
                }
            }
            let matrix = Mat3x4d::from_f32(&part.transform.data);
            for_each_control_point(part.shape, &mut |[x, y, z]| {
                let p = matrix.mul_vec(Vec3d::new(x, y, z));
                points.push([p.x, p.y, p.z]);
            });
        }
        if points.is_empty() || !points.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }

        let count = points.len() as f64;
        let centroid = scale(points.iter().copied().fold([0.0; 3], add), 1.0 / count);
        for p in &mut points {
            *p = sub(*p, centroid);
        }
        let spread = (points.iter().map(|p| dot(*p, *p)).sum::<f64>() / count).sqrt();
        Some(ItemKey {
            structure,
            centroid,
            points,
            spread,
            polygons,
        })
    }
}

/// Order-preserving integer form of a spread (non-negative, finite).
fn spread_key(spread: f64) -> u64 {
    spread.to_bits()
}

/// Representatives whose spread is close enough to match: when every point is
/// within the tolerance, so is the root mean square.
fn within(
    known: &BTreeSet<(u64, u32)>,
    spread: f64,
    tolerance: f64,
) -> impl Iterator<Item = u32> + '_ {
    let low = spread_key((spread - tolerance).max(0.0));
    let high = spread_key(spread + tolerance);
    known.range((low, 0)..=(high, u32::MAX)).map(|&(_, s)| s)
}

fn sorted_distances(points: impl Iterator<Item = Point>) -> Vec<f64> {
    let mut d: Vec<f64> = points.map(length).collect();
    d.sort_unstable_by(f64::total_cmp);
    d
}

/// The points that pin a primitive's surface, in its local space. They follow
/// the tessellator's formulas (triangulation_factory.rs) and change with it.
fn for_each_control_point(shape: &GeometryShape, emit: &mut dyn FnMut(Point)) {
    match shape {
        GeometryShape::Pyramid {
            bottom,
            top,
            offset,
            height,
        } => {
            let [ox, oy] = half2(offset);
            let h = half(*height);
            for (size, side) in [(bottom, -1.0), (top, 1.0)] {
                let [x, y] = half2(size);
                for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                    emit([sx * x + side * ox, sy * y + side * oy, side * h]);
                }
            }
        }
        GeometryShape::Box { lengths } => {
            let [x, y, z] = lengths.map(half);
            for corner in 0..8 {
                let sign = |bit: u32| if corner >> bit & 1 == 0 { -1.0 } else { 1.0 };
                emit([sign(0) * x, sign(1) * y, sign(2) * z]);
            }
        }
        GeometryShape::RectangularTorus {
            inner_radius,
            outer_radius,
            height,
            angle,
        } => {
            let h = half(*height);
            for step in 0..3 {
                let (sin, cos) = (*angle as f64 * 0.5 * step as f64).sin_cos();
                for (radius, z) in [
                    (*outer_radius, -h),
                    (*inner_radius, -h),
                    (*inner_radius, h),
                    (*outer_radius, h),
                ] {
                    emit([radius as f64 * cos, radius as f64 * sin, z]);
                }
            }
        }
        GeometryShape::CircularTorus {
            offset,
            radius,
            angle,
        } => {
            for step in 0..3 {
                let (sin, cos) = (*angle as f64 * 0.5 * step as f64).sin_cos();
                for [x, z] in ring(*radius) {
                    let r = x + *offset as f64;
                    emit([r * cos, r * sin, z]);
                }
            }
        }
        GeometryShape::EllipticalDish {
            base_radius,
            height,
        }
        | GeometryShape::SphericalDish {
            base_radius,
            height,
        } => {
            for [x, y] in ring(*base_radius) {
                emit([x, y, 0.0]);
            }
            emit([0.0, 0.0, *height as f64]);
        }
        GeometryShape::Snout {
            offset,
            bshear,
            tshear,
            radius_b,
            radius_t,
            height,
        } => {
            let [ox, oy] = half2(offset);
            let h = half(*height);
            for (radius, shear, side) in [(radius_b, bshear, -1.0), (radius_t, tshear, 1.0)] {
                let [mx, my] = shear.map(|a| (a as f64).tan());
                for [x, y] in ring(*radius) {
                    emit([x + side * ox, y + side * oy, side * h + mx * x + my * y]);
                }
            }
        }
        GeometryShape::Cylinder { radius, height } => {
            let h = half(*height);
            for z in [-h, h] {
                for [x, y] in ring(*radius) {
                    emit([x, y, z]);
                }
            }
        }
        GeometryShape::Sphere { diameter } => {
            let r = half(*diameter);
            for [x, y] in ring(*diameter * 0.5) {
                emit([x, y, 0.0]);
            }
            emit([0.0, 0.0, -r]);
            emit([0.0, 0.0, r]);
        }
        GeometryShape::Line { a, b } => {
            // the side points pin the twist of the cross drawn around the line
            let h = half(*b - *a);
            for p in [[0.0, 0.0, -h], [0.0, 0.0, h], [h, 0.0, 0.0], [0.0, h, 0.0]] {
                emit(p);
            }
        }
        GeometryShape::FacetGroup { polygons } => {
            for contour in polygons.iter().flat_map(|p| &p.contours) {
                for v in contour.vertices.chunks_exact(3) {
                    emit([v[0] as f64, v[1] as f64, v[2] as f64]);
                }
            }
        }
    }
}

fn half(v: f32) -> f64 {
    0.5 * v as f64
}

fn half2(v: &[f32; 2]) -> [f64; 2] {
    v.map(half)
}

fn ring(radius: f32) -> [[f64; 2]; RING_POINTS] {
    std::array::from_fn(|i| {
        let (sin, cos) = (TAU / RING_POINTS as f64 * i as f64).sin_cos();
        [radius as f64 * cos, radius as f64 * sin]
    })
}

/// The rotation that best carries the first points onto the second in the least
/// squares sense, both sets being relative to their centroids (Horn's
/// quaternion method). It always returns a proper rotation, also for flat or
/// collinear points, where the usual SVD solution can come back mirrored.
fn best_rotation(pairs: impl Iterator<Item = (Point, Point)>) -> Rotation {
    let mut s = [[0.0f64; 3]; 3];
    for (a, b) in pairs {
        for (row, x) in s.iter_mut().zip(a) {
            for (cell, y) in row.iter_mut().zip(b) {
                *cell += x * y;
            }
        }
    }
    let [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]] = s;
    let [w, x, y, z] = largest_eigenvector([
        [xx + yy + zz, yz - zy, zx - xz, xy - yx],
        [yz - zy, xx - yy - zz, xy + yx, zx + xz],
        [zx - xz, xy + yx, yy - xx - zz, yz + zy],
        [xy - yx, zx + xz, yz + zy, zz - xx - yy],
    ]);
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

/// Unit eigenvector of the largest eigenvalue of a symmetric matrix, by cyclic
/// Jacobi rotations.
fn largest_eigenvector(mut m: [[f64; 4]; 4]) -> [f64; 4] {
    let mut vectors: [[f64; 4]; 4] =
        std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 1.0 } else { 0.0 }));
    let size: f64 = m.iter().flatten().map(|v| v.abs()).sum();
    for _ in 0..JACOBI_SWEEPS {
        let off: f64 = (0..4)
            .flat_map(|i| (i + 1..4).map(move |j| (i, j)))
            .map(|(i, j)| m[i][j].abs())
            .sum();
        if off <= size * f64::EPSILON {
            break;
        }
        for i in 0..4 {
            for j in i + 1..4 {
                if m[i][j] == 0.0 {
                    continue;
                }
                let theta = (m[j][j] - m[i][i]) / (2.0 * m[i][j]);
                let t = theta.signum() / (theta.abs() + theta.hypot(1.0));
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                for row in &mut m {
                    (row[i], row[j]) = (c * row[i] - s * row[j], s * row[i] + c * row[j]);
                }
                let (row_i, row_j) = (m[i], m[j]);
                m[i] = std::array::from_fn(|k| c * row_i[k] - s * row_j[k]);
                m[j] = std::array::from_fn(|k| s * row_i[k] + c * row_j[k]);
                for row in &mut vectors {
                    (row[i], row[j]) = (c * row[i] - s * row[j], s * row[i] + c * row[j]);
                }
            }
        }
    }
    let best = (0..4)
        .max_by(|&a, &b| m[a][a].total_cmp(&m[b][b]))
        .unwrap_or(0);
    let v = vectors.map(|row| row[best]);
    let norm = v.iter().map(|c| c * c).sum::<f64>().sqrt();
    v.map(|c| c / norm)
}

fn add(a: Point, b: Point) -> Point {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: Point, s: f64) -> Point {
    a.map(|v| v * s)
}

fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn length(a: Point) -> f64 {
    dot(a, a).sqrt()
}

fn widen(p: [f32; 3]) -> Point {
    p.map(f64::from)
}

fn rotate(r: &Rotation, p: Point) -> Point {
    [dot(r[0], p), dot(r[1], p), dot(r[2], p)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{Contour, Polygon};
    use std::f64::consts::{FRAC_PI_2, PI};

    const TOLERANCE: f64 = 0.001;

    type Part = (GeometryShape, Mat3x4f);

    /// Rotation about a skewed axis, uniform scale, then a move.
    fn matrix(angle: f64, size: f64, at: Point) -> Mat3x4f {
        let axis = scale([1.0, 2.0, 3.0], 1.0 / 14f64.sqrt());
        let (sin, cos) = angle.sin_cos();
        let mut data = [0f32; 12];
        for col in 0..3 {
            let mut e = [0.0; 3];
            e[col] = 1.0;
            let cross = [
                axis[1] * e[2] - axis[2] * e[1],
                axis[2] * e[0] - axis[0] * e[2],
                axis[0] * e[1] - axis[1] * e[0],
            ];
            let along = dot(axis, e) * (1.0 - cos);
            for row in 0..3 {
                let v = e[row] * cos + cross[row] * sin + axis[row] * along;
                data[col * 3 + row] = (v * size) as f32;
            }
        }
        for row in 0..3 {
            data[9 + row] = at[row] as f32;
        }
        Mat3x4f { data }
    }

    /// `outer * inner`, both affine.
    fn compose(outer: &Mat3x4f, inner: &Mat3x4f) -> Mat3x4f {
        let m = Mat3x4d::from_f32(&outer.data);
        let mut data = [0f32; 12];
        for col in 0..4 {
            let v = &inner.data[col * 3..col * 3 + 3];
            let p = m.mul_vec(Vec3d::from_f32_slice(v));
            let origin = if col < 3 { &m.data[9..12] } else { &[0.0; 3] };
            for (row, value) in [p.x, p.y, p.z].into_iter().enumerate() {
                data[col * 3 + row] = (value - origin[row]) as f32;
            }
        }
        Mat3x4f { data }
    }

    fn moved(parts: &[Part], m: &Mat3x4f) -> Vec<Part> {
        parts
            .iter()
            .map(|(shape, t)| (shape.clone(), compose(m, t)))
            .collect()
    }

    fn place(matcher: &mut ItemMatcher, parts: &[Part]) -> ItemMatch {
        let parts: Vec<ItemPart> = parts
            .iter()
            .map(|(shape, transform)| ItemPart { shape, transform })
            .collect();
        matcher.place(&parts).expect("item has points")
    }

    fn support() -> Vec<Part> {
        vec![
            (
                GeometryShape::Box {
                    lengths: [200.0, 100.0, 20.0],
                },
                matrix(0.0, 0.001, [0.0, 0.0, 0.0]),
            ),
            (
                GeometryShape::Snout {
                    offset: [10.0, 5.0],
                    bshear: [0.1, 0.0],
                    tshear: [0.0, 0.2],
                    radius_b: 40.0,
                    radius_t: 25.0,
                    height: 300.0,
                },
                matrix(0.7, 0.001, [0.05, 0.02, 0.16]),
            ),
        ]
    }

    fn facets(contours: &[&[[f32; 3]]]) -> GeometryShape {
        GeometryShape::FacetGroup {
            polygons: contours
                .iter()
                .map(|c| Polygon {
                    contours: vec![Contour {
                        vertices: c.concat(),
                    }],
                })
                .collect(),
        }
    }

    const A: [f32; 3] = [0.0, 0.0, 0.0];
    const B: [f32; 3] = [1.0, 0.0, 0.0];
    const C: [f32; 3] = [1.0, 0.7, 0.0];
    const D: [f32; 3] = [0.0, 0.4, 0.0];
    const E: [f32; 3] = [0.2, 0.1, 0.5];

    fn one(shape: GeometryShape) -> Vec<Part> {
        vec![(shape, Mat3x4f::identity())]
    }

    #[test]
    fn moved_and_rotated_copy_repeats_far_from_the_origin() {
        let mut m = ItemMatcher::new(TOLERANCE);
        let item = support();
        assert_eq!(place(&mut m, &item).new_shape, Some(NewShapeReason::Unique));
        for (i, angle) in [0.3, 1.9, PI, 5.0].into_iter().enumerate() {
            let copy = moved(
                &item,
                &matrix(angle, 1.0, [2000.0, -300.0 * i as f64, 40.0]),
            );
            let hit = place(&mut m, &copy);
            assert_eq!((hit.shape, hit.new_shape), (0, None), "angle {angle}");
        }
    }

    #[test]
    fn placement_carries_the_representative_onto_the_copy() {
        let mut m = ItemMatcher::new(TOLERANCE);
        let item = support();
        let copy = moved(&item, &matrix(1.1, 1.0, [12.0, 3.0, -7.0]));
        place(&mut m, &item);
        let hit = place(&mut m, &copy);
        for ((shape, from), (_, to)) in item.iter().zip(&copy) {
            let (from, to) = (Mat3x4d::from_f32(&from.data), Mat3x4d::from_f32(&to.data));
            for_each_control_point(shape, &mut |[x, y, z]| {
                let a = from.mul_vec(Vec3d::new(x, y, z));
                let b = to.mul_vec(Vec3d::new(x, y, z));
                let off = sub(hit.placement.apply([a.x, a.y, a.z]), [b.x, b.y, b.z]);
                assert!(length(off) < 1e-4, "off by {}", length(off));
            });
        }
    }

    #[test]
    fn rotation_baked_into_facet_vertices_repeats() {
        let mut m = ItemMatcher::new(TOLERANCE);
        let corners = [[A, B, C, D], [A, B, E, D]];
        place(&mut m, &one(facets(&[&corners[0], &corners[1]])));
        let turn = matrix(2.2, 1.0, [50.0, 60.0, 70.0]);
        let baked = corners.map(|c| {
            c.map(|p| {
                let v = turn.mul_vec(crate::linalg::Vec3f::from_slice(&p));
                [v.x, v.y, v.z]
            })
        });
        let hit = place(&mut m, &one(facets(&[&baked[0], &baked[1]])));
        assert_eq!(hit.new_shape, None);
    }

    #[test]
    fn flat_plate_repeats_with_a_proper_rotation() {
        let mut m = ItemMatcher::new(TOLERANCE);
        let plate = one(facets(&[&[A, B, C, D]]));
        place(&mut m, &plate);
        let hit = place(&mut m, &moved(&plate, &matrix(1.0, 1.0, [3.0, 2.0, 1.0])));
        assert_eq!(hit.new_shape, None);
        let r = hit.placement.rotation;
        let cross = [
            r[1][1] * r[2][2] - r[1][2] * r[2][1],
            r[1][2] * r[2][0] - r[1][0] * r[2][2],
            r[1][0] * r[2][1] - r[1][1] * r[2][0],
        ];
        assert!((dot(r[0], cross) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn same_corners_with_other_polygons_do_not_repeat() {
        let mut m = ItemMatcher::new(TOLERANCE);
        place(&mut m, &one(facets(&[&[A, B, C], &[A, C, D], &[A, B, E]])));
        // same three triangles' worth of points, joined up differently
        let other = place(&mut m, &one(facets(&[&[A, B, D], &[A, C, C], &[A, B, E]])));
        assert!(other.new_shape.is_some());
        let split = place(&mut m, &one(facets(&[&[A, B, C, A, C, D], &[A, B, E]])));
        assert!(split.new_shape.is_some());
    }

    #[test]
    fn mirrored_copy_is_a_new_shape() {
        let mut m = ItemMatcher::new(TOLERANCE);
        let mirror = |p: [f32; 3]| [-p[0], p[1], p[2]];
        place(&mut m, &one(facets(&[&[A, B, C, D], &[A, B, E]])));
        let flipped = facets(&[&[A, B, C, D].map(mirror), &[A, B, E].map(mirror)]);
        assert_eq!(
            place(&mut m, &one(flipped)).new_shape,
            Some(NewShapeReason::Mirrored)
        );
        // the same mirroring, but in the matrix
        let mut negative = Mat3x4f::identity();
        negative.data[0] = -1.0;
        let item = support();
        place(&mut m, &item);
        assert_eq!(
            place(&mut m, &moved(&item, &negative)).new_shape,
            Some(NewShapeReason::Mirrored)
        );
    }

    #[test]
    fn other_scale_is_a_new_shape() {
        let mut m = ItemMatcher::new(TOLERANCE);
        let item = support();
        place(&mut m, &item);
        let bigger = moved(&item, &matrix(0.0, 1.05, [0.0; 3]));
        assert!(place(&mut m, &bigger).new_shape.is_some());
        // the size may sit in the matrix or in the parameters: same shape
        let cube = |size: f32, unit| {
            vec![(
                GeometryShape::Box {
                    lengths: [size, size, 2.0 * size],
                },
                matrix(0.0, unit, [0.0; 3]),
            )]
        };
        let first = place(&mut m, &cube(1.0, 1.0));
        let second = place(&mut m, &cube(1000.0, 0.001));
        assert_eq!((second.shape, second.new_shape), (first.shape, None));
    }

    #[test]
    fn tolerance_is_a_limit_on_every_point() {
        let cylinder = |height| {
            one(GeometryShape::Cylinder {
                radius: 0.1,
                height,
            })
        };
        let mut m = ItemMatcher::new(TOLERANCE);
        place(&mut m, &cylinder(1.0));
        // both ends move by half the difference
        assert_eq!(place(&mut m, &cylinder(1.0018)).new_shape, None);
        assert!(place(&mut m, &cylinder(1.0022)).new_shape.is_some());
    }

    #[test]
    fn vertex_order_is_reported() {
        let mut m = ItemMatcher::new(TOLERANCE);
        place(&mut m, &one(facets(&[&[A, B, C, D], &[A, B, E]])));
        // the second polygon first
        assert_eq!(
            place(&mut m, &one(facets(&[&[A, B, E], &[A, B, C, D]]))).new_shape,
            Some(NewShapeReason::Reordered)
        );
    }

    #[test]
    fn half_turn_of_a_torus_is_told_apart_by_its_angle() {
        let torus = |angle| {
            one(GeometryShape::CircularTorus {
                offset: 0.3,
                radius: 0.05,
                angle,
            })
        };
        let mut m = ItemMatcher::new(TOLERANCE);
        place(&mut m, &torus(FRAC_PI_2 as f32));
        assert!(place(&mut m, &torus(PI as f32)).new_shape.is_some());
        assert_eq!(place(&mut m, &torus(FRAC_PI_2 as f32)).new_shape, None);
    }

    #[test]
    fn items_without_usable_points_have_no_shape() {
        let mut m = ItemMatcher::new(TOLERANCE);
        assert!(m.place(&[]).is_none());
        let broken = facets(&[&[A, B, [f32::NAN, 0.0, 0.0]]]);
        let transform = Mat3x4f::identity();
        assert!(
            m.place(&[ItemPart {
                shape: &broken,
                transform: &transform
            }])
            .is_none()
        );
    }
}
