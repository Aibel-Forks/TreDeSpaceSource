//! The report as text and as JSON.

use serde_json::{Value, json};

use crate::Run;
use crate::stats::{Collector, Group, Matching, Savings, Sizing, Totals};

const GROUPS: [(Group, &str); 3] = [
    (Group::All, "all items"),
    (Group::Parametric, "no facets"),
    (Group::Facets, "with facets"),
];

pub fn text(c: &Collector, sizing: Sizing, runs: &[Run], top: usize) {
    println!("\n=== Instancing report ({} sizes) ===", sizing.name);

    println!("\nModel as it is today");
    println!(
        "{:<12} {:>9} {:>12} {:>10} {:>12} {:>12}",
        "", "items", "triangles", "meshlets", "geometry MB", "records MB"
    );
    for (group, label) in GROUPS {
        let t = c.totals(group, None, sizing);
        println!(
            "{label:<12} {:>9} {:>12} {:>10} {:>12} {:>12}",
            t.items,
            t.triangles,
            t.meshlets,
            mb(t.geometry_bytes),
            mb(t.record_bytes)
        );
    }

    for m in &c.matchings {
        matching_text(c, m, sizing, top);
    }

    println!("\nImport runs");
    for run in runs {
        println!("  {}", run.describe());
    }
    println!(
        "\n\"% of model\" is of geometry + meshlet records. Tracked VRAM in the viewer also\n\
         holds per-item state and render targets, so the share of that is a little lower."
    );
}

fn matching_text(c: &Collector, m: &Matching, sizing: Sizing, top: usize) {
    println!(
        "\n--- Every point within {} mm (matching took {:.0} ms) ---",
        m.tolerance * 1000.0,
        m.time.as_secs_f64() * 1000.0
    );
    println!(
        "{:<12} {:<13} {:>9} {:>9} {:>10} {:>10} {:>10} {:>10}",
        "", "shared", "shapes", "repeated", "too small", "saved MB", "% of geom", "% of model"
    );
    for (group, label) in GROUPS {
        let t = c.totals(group, None, sizing);
        for (s, scope) in [
            (c.savings_per_zone(m, group, None, sizing), "in each zone"),
            (c.savings_shared(m, group, sizing), "across zones"),
        ] {
            println!(
                "{label:<12} {scope:<13} {:>9} {:>9} {:>10} {:>10} {:>10.1} {:>10.1}",
                s.shapes,
                s.repeated,
                s.not_worth_it,
                mb(s.bytes),
                percent(s.bytes, t.geometry_bytes),
                percent(s.bytes, t.model_bytes())
            );
        }
    }

    println!("(too small: repeated, but the matrices cost more than sharing saves)");

    println!("\nItems found nowhere else, by reason");
    for (group, label) in GROUPS {
        let u = c.unmatched(m, group);
        println!(
            "{label:<12} unique {}, mirrored {}, fit failed {}, other vertex order {}, no key {}",
            u.unique, u.mirrored, u.fit_failed, u.reordered, u.no_key
        );
    }

    println!("\nPer zone");
    println!(
        "{:>9} {:>10} {:>12} {:>10} {:>10} {:>10}  zone",
        "items", "meshlets", "geometry MB", "saved MB", "% of geom", "% of model"
    );
    for (index, zone) in c.zones.iter().enumerate() {
        let index = Some(index as u32);
        let t = c.totals(Group::All, index, sizing);
        let s = c.savings_per_zone(m, Group::All, index, sizing);
        println!(
            "{:>9} {:>10} {:>12} {:>10} {:>10.1} {:>10.1}  {zone}",
            t.items,
            t.meshlets,
            mb(t.geometry_bytes),
            mb(s.bytes),
            percent(s.bytes, t.geometry_bytes),
            percent(s.bytes, t.model_bytes())
        );
    }

    println!("\nShapes that save most (across zones)");
    println!(
        "{:>8} {:>10} {:>10}  first seen as",
        "copies", "triangles", "saved KB"
    );
    for shape in c.top_shapes(m, sizing, top) {
        println!(
            "{:>8} {:>10} {:>10.1}  {}",
            shape.copies,
            shape.triangles,
            shape.saved as f64 / 1024.0,
            shape.name
        );
    }
}

pub fn json(c: &Collector, sizing: Sizing, runs: &[Run], top: usize) -> Value {
    json!({
        "sizing": {
            "draw_path": sizing.name,
            "meshlet_bytes": sizing.meshlet_bytes,
            "triangle_bytes": sizing.triangle_bytes,
        },
        "runs": runs.iter().map(Run::to_json).collect::<Vec<_>>(),
        "matchings": c.matchings.iter().map(|m| matching_json(c, m, sizing, top)).collect::<Vec<_>>(),
    })
}

fn matching_json(c: &Collector, m: &Matching, sizing: Sizing, top: usize) -> Value {
    let group = |group: Group| {
        let u = c.unmatched(m, group);
        let totals = c.totals(group, None, sizing);
        json!({
            "per_zone": savings_json(&c.savings_per_zone(m, group, None, sizing), &totals),
            "across_zones": savings_json(&c.savings_shared(m, group, sizing), &totals),
            "totals": totals_json(&totals),
            "unmatched_reason": {
                "unique": u.unique,
                "mirrored": u.mirrored,
                "fit_failed": u.fit_failed,
                "reordered": u.reordered,
                "no_key": u.no_key,
            },
        })
    };
    let zones: Vec<Value> = c
        .zones
        .iter()
        .enumerate()
        .map(|(index, name)| {
            let index = Some(index as u32);
            let totals = c.totals(Group::All, index, sizing);
            let saved = c.savings_per_zone(m, Group::All, index, sizing);
            json!({
                "zone": name,
                "totals": totals_json(&totals),
                "per_zone": savings_json(&saved, &totals),
            })
        })
        .collect();
    let top: Vec<Value> = c
        .top_shapes(m, sizing, top)
        .into_iter()
        .map(|s| {
            json!({
                "name": s.name,
                "copies": s.copies,
                "triangles": s.triangles,
                "bytes_saved_net": s.saved,
            })
        })
        .collect();

    json!({
        "tolerance_mm": m.tolerance * 1000.0,
        "match_ms": m.time.as_secs_f64() * 1000.0,
        "all": group(Group::All),
        "without_facets": group(Group::Parametric),
        "with_facets": group(Group::Facets),
        "zones": zones,
        "top_shapes": top,
    })
}

fn totals_json(t: &Totals) -> Value {
    json!({
        "items": t.items,
        "triangles": t.triangles,
        "meshlets": t.meshlets,
        "geometry_bytes": t.geometry_bytes,
        "record_bytes": t.record_bytes,
    })
}

fn savings_json(s: &Savings, t: &Totals) -> Value {
    json!({
        "shapes": s.shapes,
        "shapes_repeated": s.repeated,
        "shapes_not_worth_sharing": s.not_worth_it,
        "bytes_saved_net": s.bytes,
        "percent_of_geometry": percent(s.bytes, t.geometry_bytes),
        "percent_of_model": percent(s.bytes, t.model_bytes()),
    })
}

fn mb(bytes: u64) -> String {
    format!("{:.2}", bytes as f64 / (1024.0 * 1024.0))
}

fn percent(part: u64, whole: u64) -> f64 {
    if whole == 0 {
        return 0.0;
    }
    100.0 * part as f64 / whole as f64
}
