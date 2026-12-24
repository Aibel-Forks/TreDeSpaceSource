//! Finds items that are copies of each other while the assembly is walked,
//! for the cooker's item-level instancing.
//!
//! STEP says what repeats: a product is defined once and placed many times.
//! Shapes are keyed by the content of the local mesh and not by the product,
//! because exporters also write the same part as several products. Nothing is
//! compared here beyond that key — the cooker checks every copy against the
//! shape it would share, corner by corner.

use std::collections::HashMap;

use crate::geom::M4;
use crate::glb::ItemPlacement;
use crate::mesh::MeshSet;

/// How far a placement matrix may be from a uniformly scaled rotation.
const MATRIX_TOLERANCE: f64 = 1e-6;
/// Scales are compared in steps of this relative size.
const SCALE_STEP: f64 = 1e-5;

/// Local mesh content, scale and handedness: what has to be equal for two
/// items to differ by a rotation and a translation only.
type ShapeKey = ([u8; 16], i64, bool);

/// The shapes met so far, and the product being placed.
#[derive(Default)]
pub(crate) struct Repeats {
    shapes: HashMap<ShapeKey, u32>,
    /// Content of each product's colour parts; the products are immutable.
    contents: HashMap<u32, Vec<[u8; 16]>>,
    /// Shape per colour part of the product being placed, and its motion.
    /// Empty when the product cannot be shared as it is placed here.
    current: Vec<u32>,
    motion: Motion,
}

#[derive(Clone, Copy, Default)]
struct Motion {
    rotation: [[f64; 3]; 3],
    scale: f64,
    is_mirrored: bool,
    translation: [f64; 3],
}

impl Repeats {
    /// Start placing product `pd`, whose local mesh is `set`, at `world`.
    pub(crate) fn meet(&mut self, pd: u32, set: &MeshSet, world: &M4) {
        self.current.clear();
        let Some(motion) = motion_of(world) else {
            return;
        };
        let scale = (motion.scale.ln() / SCALE_STEP).round() as i64;
        let contents = self
            .contents
            .entry(pd)
            .or_insert_with(|| set.parts.iter().map(|(_, m)| m.content_hash()).collect());
        for content in contents {
            let next = self.shapes.len() as u32;
            let key = (*content, scale, motion.is_mirrored);
            self.current.push(*self.shapes.entry(key).or_insert(next));
        }
        self.motion = motion;
    }

    /// Where item `id`, colour part `part` of the product being placed, sits.
    pub(crate) fn placement(&self, part: usize, id: u32) -> Option<ItemPlacement> {
        self.current.get(part).map(|&shape| ItemPlacement {
            id,
            shape,
            rotation: self.motion.rotation,
            translation: self.motion.translation,
        })
    }
}

/// Take a placement matrix apart; `None` when it shears or scales the axes
/// differently.
fn motion_of(world: &M4) -> Option<Motion> {
    let m = &world.0;
    let axis = |k: usize| [m[k * 4], m[k * 4 + 1], m[k * 4 + 2]];
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let (x, y, z) = (axis(0), axis(1), axis(2));
    let scale = dot(x, x).sqrt();
    if !scale.is_normal() {
        return None;
    }
    let [x, y, z] = [x, y, z].map(|a| a.map(|v| v / scale));
    let is_rotation = [
        dot(y, y) - 1.0,
        dot(z, z) - 1.0,
        dot(x, y),
        dot(y, z),
        dot(z, x),
    ]
    .iter()
    .all(|e| e.abs() < MATRIX_TOLERANCE);
    if !is_rotation {
        return None;
    }
    let cross = [
        x[1] * y[2] - x[2] * y[1],
        x[2] * y[0] - x[0] * y[2],
        x[0] * y[1] - x[1] * y[0],
    ];
    Some(Motion {
        rotation: std::array::from_fn(|row| [x[row], y[row], z[row]]),
        scale,
        is_mirrored: dot(cross, z) < 0.0,
        translation: [m[12], m[13], m[14]],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::v3;

    #[test]
    fn a_placement_matrix_is_taken_apart() {
        let turned = M4::from_frame(
            v3(1.0, 2.0, 3.0),
            v3(0.0, 1.0, 0.0),
            v3(-1.0, 0.0, 0.0),
            v3(0.0, 0.0, 1.0),
        );
        let m = motion_of(&turned.mul(M4::scale_uniform(0.001))).unwrap();
        assert!((m.scale - 0.001).abs() < 1e-15);
        assert!(!m.is_mirrored);
        assert_eq!(m.translation, [1.0, 2.0, 3.0]);
        assert_eq!(m.rotation[1], [1.0, 0.0, 0.0], "x becomes y");

        let mut mirrored = M4::IDENTITY;
        mirrored.0[10] = -1.0;
        assert!(motion_of(&mirrored).unwrap().is_mirrored);

        let mut stretched = M4::IDENTITY;
        stretched.0[5] = 1.1;
        assert!(motion_of(&stretched).is_none());
        assert!(motion_of(&M4([0.0; 16])).is_none());
    }
}
