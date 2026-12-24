//! Collects every drawn item with the shape each matcher gave it, and turns
//! that into the numbers of the report.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use rvm_core::geometry::GeometryShape;
use rvm_core::item_match::{ItemMatcher, ItemPart, NewShapeReason};
use rvm_core::rvm_parser::MetaNode;

use crate::cooked::ItemCost;

/// One 4×3 f32 matrix per placement of a shared shape.
const PLACEMENT_BYTES: u64 = 48;
/// Quantized position, u16x4 (pack.ts POSITION_BYTES_PER_VERTEX).
const VERTEX_BYTES: u64 = 8;

/// GPU bytes per meshlet and per triangle on a draw path: the figures of
/// src/lib/render/drawLayout.ts (`meshletBytes`, `gpuSizingOf`).
#[derive(Clone, Copy)]
pub struct Sizing {
    pub name: &'static str,
    pub meshlet_bytes: u64,
    pub triangle_bytes: u64,
}

pub const VERTEX_PULL: Sizing = Sizing {
    name: "vertex pull",
    meshlet_bytes: 100,
    triangle_bytes: 3,
};
pub const MULTI_DRAW: Sizing = Sizing {
    name: "multi-draw indirect",
    meshlet_bytes: 160,
    triangle_bytes: 6,
};

/// Which items a row of the report covers.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Group {
    All,
    Parametric,
    Facets,
}

/// One drawn item. Its shapes sit at the same index in every [`Matching`].
struct Item {
    zone: u32,
    has_facets: bool,
    vertices: u32,
    triangles: u32,
    meshlets: u32,
}

/// One matcher (one tolerance) and what it found.
pub struct Matching {
    pub tolerance: f64,
    pub time: Duration,
    matcher: ItemMatcher,
    /// Per drawn item; `None` = the matcher could not key it.
    item_shapes: Vec<Option<u32>>,
    /// Per shape: why its first item matched nothing, and that item's name.
    reasons: Vec<NewShapeReason>,
    names: Vec<String>,
}

/// An item seen by the matchers whose site is not cooked yet.
struct Pending {
    has_facets: bool,
    shapes: Vec<Option<u32>>,
}

pub struct Collector {
    pub zones: Vec<String>,
    pub matchings: Vec<Matching>,
    items: Vec<Item>,
    pending: HashMap<u32, Pending>,
}

#[derive(Default)]
pub struct Totals {
    pub items: u64,
    pub triangles: u64,
    pub meshlets: u64,
    pub geometry_bytes: u64,
    pub record_bytes: u64,
}

/// Result of sharing every shape that pays for its placements.
#[derive(Default)]
pub struct Savings {
    pub shapes: u64,
    pub repeated: u64,
    /// Repeated shapes whose matrices cost more than sharing saves.
    pub not_worth_it: u64,
    pub bytes: u64,
}

/// Why items stay baked, counted over shapes with a single copy anywhere.
#[derive(Default)]
pub struct Unmatched {
    pub no_key: u64,
    pub unique: u64,
    pub mirrored: u64,
    pub fit_failed: u64,
    pub reordered: u64,
}

pub struct TopShape {
    pub name: String,
    pub copies: u64,
    pub triangles: u32,
    pub saved: u64,
}

/// Copies of one shape within one scope.
#[derive(Clone, Copy, Default)]
struct Copies {
    count: u64,
    bytes: u64,
    /// The dearest copy: the baked copies differ a little, because each is
    /// welded on the world grid, so the one kept is assumed to be the largest.
    largest: u64,
    triangles: u32,
}

impl Copies {
    fn add(&mut self, bytes: u64, triangles: u32) {
        self.count += 1;
        self.bytes += bytes;
        self.largest = self.largest.max(bytes);
        self.triangles = self.triangles.max(triangles);
    }

    /// Bytes saved by sharing, placements paid for; 0 when it does not pay.
    fn saved(&self) -> u64 {
        if self.count < 2 {
            return 0;
        }
        (self.bytes - self.largest).saturating_sub(self.count * PLACEMENT_BYTES)
    }
}

impl Totals {
    pub fn model_bytes(&self) -> u64 {
        self.geometry_bytes + self.record_bytes
    }
}

impl Item {
    fn geometry_bytes(&self, sizing: Sizing) -> u64 {
        self.vertices as u64 * VERTEX_BYTES + self.triangles as u64 * sizing.triangle_bytes
    }
}

impl Collector {
    pub fn new(tolerances: &[f64]) -> Self {
        Collector {
            zones: Vec::new(),
            matchings: tolerances
                .iter()
                .map(|&tolerance| Matching {
                    tolerance,
                    time: Duration::ZERO,
                    matcher: ItemMatcher::new(tolerance),
                    item_shapes: Vec::new(),
                    reasons: Vec::new(),
                    names: Vec::new(),
                })
                .collect(),
            items: Vec::new(),
            pending: HashMap::new(),
        }
    }

    /// Item hook: match one item while its source shapes are still there.
    pub fn see_item(&mut self, node: &MetaNode) {
        let parts: Vec<ItemPart> = node
            .primitives
            .iter()
            .filter_map(|p| {
                Some(ItemPart {
                    shape: p.shape.as_ref()?,
                    transform: &p.world_transform,
                })
            })
            .collect();
        let has_facets = parts
            .iter()
            .any(|p| matches!(p.shape, GeometryShape::FacetGroup { .. }));
        let shapes = self
            .matchings
            .iter_mut()
            .map(|m| {
                let start = Instant::now();
                let found = m.matcher.place(&parts);
                m.time += start.elapsed();
                let found = found?;
                if let Some(reason) = found.new_shape {
                    m.reasons.push(reason);
                    m.names.push(String::new());
                }
                Some(found.shape)
            })
            .collect();
        self.pending.insert(node.id, Pending { has_facets, shapes });
    }

    /// A site was cooked: join its items with their GPU cost. Items that ended
    /// up without triangles are not drawn and drop out here.
    pub fn finish_zone(&mut self, zone: String, costs: &[ItemCost], names: &HashMap<u32, String>) {
        let zone_index = self.zones.len() as u32;
        self.zones.push(zone);
        let mut pending = std::mem::take(&mut self.pending);
        for cost in costs {
            let Some(item) = pending.remove(&cost.id) else {
                continue;
            };
            self.items.push(Item {
                zone: zone_index,
                has_facets: item.has_facets,
                vertices: cost.vertices,
                triangles: cost.triangles,
                meshlets: cost.meshlets,
            });
            for (m, shape) in self.matchings.iter_mut().zip(item.shapes) {
                m.item_shapes.push(shape);
                if let Some(name) = shape.and_then(|s| m.names.get_mut(s as usize))
                    && name.is_empty()
                {
                    *name = names.get(&cost.id).cloned().unwrap_or_default();
                }
            }
        }
    }

    pub fn totals(&self, group: Group, zone: Option<u32>, sizing: Sizing) -> Totals {
        let mut t = Totals::default();
        for (_, item) in self.select(group, zone) {
            t.items += 1;
            t.triangles += item.triangles as u64;
            t.meshlets += item.meshlets as u64;
            t.geometry_bytes += item.geometry_bytes(sizing);
        }
        t.record_bytes = t.meshlets * sizing.meshlet_bytes;
        t
    }

    /// Savings when every zone keeps its own copy of a shape, which is what
    /// loading and unloading by zone needs.
    pub fn savings_per_zone(
        &self,
        matching: &Matching,
        group: Group,
        zone: Option<u32>,
        sizing: Sizing,
    ) -> Savings {
        savings(self.copies(matching, group, zone, sizing, |item| item.zone))
    }

    /// Savings when all zones of all files share one library of shapes.
    pub fn savings_shared(&self, matching: &Matching, group: Group, sizing: Sizing) -> Savings {
        savings(self.copies(matching, group, None, sizing, |_| 0))
    }

    pub fn unmatched(&self, matching: &Matching, group: Group) -> Unmatched {
        let mut counts = Unmatched::default();
        let mut copies = vec![0u32; matching.reasons.len()];
        for (index, _) in self.select(group, None) {
            match matching.item_shapes[index] {
                Some(shape) => copies[shape as usize] += 1,
                None => counts.no_key += 1,
            }
        }
        for (reason, _) in matching.reasons.iter().zip(&copies).filter(|c| *c.1 == 1) {
            *match reason {
                NewShapeReason::Unique => &mut counts.unique,
                NewShapeReason::Mirrored => &mut counts.mirrored,
                NewShapeReason::FitFailed => &mut counts.fit_failed,
                NewShapeReason::Reordered => &mut counts.reordered,
            } += 1;
        }
        counts
    }

    /// The shapes that save most when shared across everything.
    pub fn top_shapes(&self, matching: &Matching, sizing: Sizing, limit: usize) -> Vec<TopShape> {
        let copies = self.copies(matching, Group::All, None, sizing, |_| 0);
        let mut top: Vec<TopShape> = copies
            .into_iter()
            .filter(|(_, c)| c.saved() > 0)
            .map(|((_, shape), c)| TopShape {
                name: matching.names[shape as usize].clone(),
                copies: c.count,
                triangles: c.triangles,
                saved: c.saved(),
            })
            .collect();
        top.sort_by(|a, b| b.saved.cmp(&a.saved).then_with(|| a.name.cmp(&b.name)));
        top.truncate(limit);
        top
    }

    fn select(&self, group: Group, zone: Option<u32>) -> impl Iterator<Item = (usize, &Item)> {
        self.items.iter().enumerate().filter(move |(_, item)| {
            zone.is_none_or(|z| z == item.zone)
                && (group == Group::All || (group == Group::Facets) == item.has_facets)
        })
    }

    /// Copies per (scope, shape).
    fn copies(
        &self,
        matching: &Matching,
        group: Group,
        zone: Option<u32>,
        sizing: Sizing,
        scope: impl Fn(&Item) -> u32,
    ) -> HashMap<(u32, u32), Copies> {
        let mut copies: HashMap<(u32, u32), Copies> = HashMap::new();
        for (index, item) in self.select(group, zone) {
            if let Some(shape) = matching.item_shapes[index] {
                copies
                    .entry((scope(item), shape))
                    .or_default()
                    .add(item.geometry_bytes(sizing), item.triangles);
            }
        }
        copies
    }
}

fn savings(copies: HashMap<(u32, u32), Copies>) -> Savings {
    let mut s = Savings::default();
    for c in copies.values() {
        s.shapes += 1;
        if c.count > 1 {
            s.repeated += 1;
            s.not_worth_it += (c.saved() == 0) as u64;
        }
        s.bytes += c.saved();
    }
    s
}
