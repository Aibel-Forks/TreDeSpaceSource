//! Per-item GPU cost, read back from a cooked `.tdp`: the vertices, triangles
//! and meshlets the viewer uploads, not an estimate from the source mesh.

use bytemuck::Pod;
use cad_format::{ColorGroupHeader, MeshletDesc, ModelFileHeader};

/// Header bytes format v8 (dense bounds) and v9 (cell table) add in front of
/// the colour groups.
const V8_EXTRA_BYTES: usize = 24;
const V9_EXTRA_BYTES: usize = 16;

/// What one draw range costs. Vertices are counted per meshlet: one shared by
/// two meshlets is stored twice.
#[derive(Clone, Copy, Default)]
pub struct ItemCost {
    pub id: u32,
    pub vertices: u32,
    pub triangles: u32,
    pub meshlets: u32,
}

pub fn item_costs(file: &[u8]) -> Result<Vec<ItemCost>, String> {
    let header: ModelFileHeader = read(file, 0)?;
    let mut groups_at = size_of::<ModelFileHeader>();
    if header.format_version >= 8 {
        groups_at += V8_EXTRA_BYTES;
    }
    if header.format_version >= 9 {
        groups_at += V9_EXTRA_BYTES;
    }

    let mut costs = Vec::new();
    for group in 0..header.color_group_count as usize {
        let group: ColorGroupHeader =
            read(file, groups_at + group * size_of::<ColorGroupHeader>())?;
        let ranges = group.draw_range_count as usize;
        // ids, starts, counts, meshlet starts, meshlet counts
        let table: Vec<u32> = (0..ranges * 5)
            .map(|i| read(file, group.draw_range_offset as usize + i * 4))
            .collect::<Result<_, _>>()?;
        let descs = meshlet_descs(file, &group)?;
        for range in 0..ranges {
            let first = table[ranges * 3 + range] as usize;
            let meshlets = table[ranges * 4 + range];
            let own = descs
                .get(first..first + meshlets as usize)
                .ok_or("draw range meshlets out of bounds")?;
            costs.push(ItemCost {
                id: table[range],
                vertices: own.iter().map(|d| d.vertex_count).sum(),
                triangles: own.iter().map(|d| d.triangle_count).sum(),
                meshlets,
            });
        }
    }
    Ok(costs)
}

fn meshlet_descs(file: &[u8], group: &ColorGroupHeader) -> Result<Vec<MeshletDesc>, String> {
    if group.meshlet_count == 0 {
        return Ok(Vec::new());
    }
    let start = group.meshlet_desc_offset as usize;
    let encoded = file
        .get(start..start + group.meshlet_desc_csize as usize)
        .ok_or("meshlet descriptors out of bounds")?;
    let words: Vec<[u32; 10]> =
        meshopt::decode_vertex_buffer(encoded, group.meshlet_count as usize)
            .map_err(|e| format!("meshlet descriptors: {e}"))?;
    Ok(words.into_iter().map(bytemuck::cast).collect())
}

fn read<T: Pod>(file: &[u8], at: usize) -> Result<T, String> {
    file.get(at..at + size_of::<T>())
        .map(bytemuck::pod_read_unaligned)
        .ok_or_else(|| format!("cooked file truncated at {at}"))
}
