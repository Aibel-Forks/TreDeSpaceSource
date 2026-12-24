// Pure geometry packing: ParsedModel -> flat typed arrays ready for GPU
// upload. Runs inside the model-database worker so multi-second packing of
// big models never blocks the main thread; every array is transferable.
import type { GpuSizing } from '../render/drawLayout';
import type { ColorGroup, ParsedModel, SharedShapes } from './format';
import { ColorTable, isUnrotated, placementOfItems, placePoint, rotateByQuaternion } from './placement';

export const MESHLET_STRIDE = 36; // packed MeshletCull words in shaders/cull.ts (9 u32)
export const INFO_STRIDE_WORDS = 8; // MeshletInfo: {aabb_min, cg, aabb_scale, item}

export interface PackedModel {
  name: string;
  boundsMin: [number, number, number];
  boundsMax: [number, number, number];
  /** v8 percentile dense bounds (null on v7 files). */
  denseMin: [number, number, number] | null;
  denseMax: [number, number, number] | null;
  meshletCount: number;
  triangleCount: number;
  itemCount: number;
  cgCount: number;
  /** u16x4 quantized positions (8 B/vertex). */
  positionsQ: Uint16Array;
  /** 2× snorm16 octahedral normals per vertex (parallel to positionsQ), or
   *  null when the model shades flat. Read as array<u32> on the GPU. */
  normalsQ: Int16Array | null;
  /** u8 meshlet-local indices (a meshlet has ≤ 64 vertices), trimmed and
   *  zero-padded to a multiple of 4 bytes. The renderer widens them to u16 on
   *  the GPU only for the MDI path's hardware index buffer. */
  indices8: Uint8Array;
  /** MeshletCull records (64 B each). */
  cull: ArrayBuffer;
  /** MeshletInfo records (32 B each); .item is the DENSE local ItemIndex. */
  meshletInfo: ArrayBuffer;
  /** RGBA per colour group, then a colour + rotation pair per distinct
   *  placement of a shared shape (placement.ts ColorTable). */
  cgColors: Float32Array;
  /** per-item world AABB [minx,miny,minz,maxx,maxy,maxz] — stays in the worker. */
  itemBounds: Float32Array;
}

/**
 * Quantize the meshlet cone to s8x4 (WGSL unpack4x8snorm layout: byte 0 = x).
 * The cutoff rounds UP one extra 1/127 step so the quantized-axis error
 * (≤ √3·0.5/127 on the dot product) can never cull a visible cluster; a file
 * cutoff ≥ 1 stays the exact 1.0 degenerate marker (cone test skipped).
 */
function packCone(ax: number, ay: number, az: number, cutoff: number): number {
  const s8 = (v: number): number => Math.max(-127, Math.min(127, Math.round(v * 127))) & 0xff;
  const cut = cutoff >= 1 ? 127 : Math.max(-127, Math.min(127, Math.ceil(cutoff * 127) + 1)) & 0xff;
  return (s8(ax) | (s8(ay) << 8) | (s8(az) << 16) | (cut << 24)) >>> 0;
}

/**
 * Mixed-residency pack (VRAM-budget tier 2.5): ONE packed model whose
 * per-item geometry comes from `full` (useFull[item] = 1) or `coarse` (0) —
 * near items sharp, the rest coarse, complete item table, exclusive per item.
 * Both parses must come from the same import (identical item table, color
 * groups, and draw-range order — the invariant the coarse cook guarantees
 * and the caller asserts). An item with useFull=0 and no coarse parse is
 * dropped to zero meshlets (like the cook's tiny-item cut), and `useFull[i]
 * = 2` drops the item unconditionally (tiny-and-far / hidden cuts). Unlike
 * packModel, vertex/index streams are COMPACTED — skipped meshlets would
 * otherwise leave gaps in the buffers.
 */
export const ITEM_DROP = 2;

const POSITION_BYTES_PER_VERTEX = 8;
const NORMAL_BYTES_PER_VERTEX = 4;

/** u8 index array for `indexCount` indices, padded to a whole number of u32
 *  words (writeBuffer sizes and the shaders' array<u32> reads). */
function allocIndices8(indexCount: number): Uint8Array {
  return new Uint8Array(Math.ceil(indexCount / 4) * 4);
}

/** Whether a pack of these parses would carry an authored-normal stream: the
 *  packer only emits one when EVERY color group of every source has normals. */
export function hasAuthoredNormals(full: ParsedModel, coarse: ParsedModel | null): boolean {
  const hasNormals = (m: ParsedModel) =>
    m.colorGroups.every((cg) => cg.normals != null) && (!m.shared || m.shared.library.normals != null);
  return full.colorGroups.length > 0 && hasNormals(full) && (!coarse || hasNormals(coarse));
}

/** Estimated GPU bytes per item at full detail — what the mixed pack's greedy
 *  fill budgets with. Positions, indices, the per-meshlet records, and the
 *  normal stream when the model has one (omitting it under-estimated
 *  smooth-shaded models by a third of their vertex bytes, so mixed packs
 *  overshot their target). `sizing` is the renderer's current layout
 *  (drawLayout.ts): index width and per-meshlet records depend on the draw
 *  path and on which optional lists the model holds. An item placed from a
 *  shared shape costs only its records here: see {@link sharedShapeCosts}. */
export function estimateItemFullBytes(full: ParsedModel, withNormals: boolean, sizing: GpuSizing): Float32Array {
  const est = new Float32Array(full.itemCount);
  const drToItem = itemsByDrawRange(full);
  const vertexBytes = vertexBytesOf(withNormals);
  full.colorGroups.forEach((cg, cgIdx) => {
    for (let d = 0; d < cg.drawRangeCount; d++) {
      est[drToItem[cgIdx][d]] +=
        rangeGeometryBytes(cg, d, vertexBytes, sizing) + cg.drMeshletCounts[d] * sizing.meshletBytes;
    }
  });
  if (full.shared) {
    const { library, item, shape } = full.shared;
    for (let p = 0; p < item.length; p++) {
      est[item[p]] += library.drMeshletCounts[shape[p]] * sizing.meshletBytes;
    }
  }
  return est;
}

/** What the shared shapes of a model cost at full detail. `bytes[shape]` is
 *  paid once, by the first item that uses it; `shapeOf[item]` is -1 for an item
 *  with triangles of its own. */
export interface SharedShapeCosts {
  shapeOf: Int32Array;
  bytes: Float32Array;
}

/** Vertex and index bytes of each shared shape, or null when the model has
 *  none. Goes with {@link estimateItemFullBytes}. */
export function sharedShapeCosts(full: ParsedModel, withNormals: boolean, sizing: GpuSizing): SharedShapeCosts | null {
  if (!full.shared) {
    return null;
  }
  const { library, item, shape } = full.shared;
  const bytes = new Float32Array(library.drawRangeCount);
  for (let d = 0; d < bytes.length; d++) {
    bytes[d] = rangeGeometryBytes(library, d, vertexBytesOf(withNormals), sizing);
  }
  const shapeOf = new Int32Array(full.itemCount).fill(-1);
  for (let p = 0; p < item.length; p++) {
    shapeOf[item[p]] = shape[p];
  }
  return { shapeOf, bytes };
}

function vertexBytesOf(withNormals: boolean): number {
  return POSITION_BYTES_PER_VERTEX + (withNormals ? NORMAL_BYTES_PER_VERTEX : 0);
}

function rangeGeometryBytes(cg: ColorGroup, range: number, vertexBytes: number, sizing: GpuSizing): number {
  let bytes = 0;
  const start = cg.drMeshletStarts[range];
  for (let k = 0; k < cg.drMeshletCounts[range]; k++) {
    const off = (start + k) * 40;
    bytes +=
      cg.descs.getUint32(off + 8, true) * vertexBytes +
      cg.descs.getUint32(off + 12, true) * sizing.indexBytesPerTriangle;
  }
  return bytes;
}

/** The items section inverted: (colour group, draw range) -> dense item. */
function itemsByDrawRange(model: ParsedModel): Uint32Array[] {
  const out = model.colorGroups.map((cg) => new Uint32Array(cg.drawRangeCount));
  for (let i = 0; i < model.itemCount; i++) {
    out[model.itemToCg[i]][model.itemToDr[i]] = i;
  }
  return out;
}

/** Item boxes before any meshlet has grown them. */
function emptyItemBounds(itemCount: number): Float32Array {
  const out = new Float32Array(itemCount * 6);
  // strided fill — `set([...])` allocated a six-element JS array per item
  for (let i = 0; i < out.length; i += 6) {
    out[i] = Infinity;
    out[i + 1] = Infinity;
    out[i + 2] = Infinity;
    out[i + 3] = -Infinity;
    out[i + 4] = -Infinity;
    out[i + 5] = -Infinity;
  }
  return out;
}

/**
 * Upgrade-only merge of freshly packed item bounds into a model's stored ones:
 * items whose stored bounds are non-finite adopt the incoming bounds when
 * those are finite. Finite stored bounds are never touched.
 *
 * Why this exists: the DbModel's itemBounds are written once at addModel and
 * every repack discards the variant's bounds — correct when addModel saw the
 * FULL file, but the VRAM-budget initial load feeds addModel the COARSE file,
 * whose cooker-cut tiny items have no meshlets and therefore ±Infinity bounds.
 * Those items were unselectable-in-space forever (focus/clip-fit returned
 * null) even after the budget was turned off. This heals them on the first
 * repack that packs the item with geometry (full promote, mixed pack, or a
 * coarse refresh for items the coarsen kept).
 */
export function healItemBounds(stored: Float32Array, incoming: Float32Array): number {
  let healed = 0;
  const n = Math.min(stored.length, incoming.length);
  for (let b = 0; b < n; b += 6) {
    if (!Number.isFinite(stored[b]) && Number.isFinite(incoming[b])) {
      for (let k = 0; k < 6; k++) {
        stored[b + k] = incoming[b + k];
      }
      healed++;
    }
  }
  return healed;
}

/** One parse a mixed pack draws from. A shared shape is copied into the pack
 *  the first time one of its items is packed; `libraryVertex` / `libraryIndex`
 *  remember where, per library meshlet (-1 = not yet). */
interface PackSource {
  model: ParsedModel;
  placementOf: Int32Array | null;
  libraryVertex: Int32Array;
  libraryIndex: Int32Array;
}

function packSource(model: ParsedModel): PackSource {
  const libraryMeshlets = model.shared?.library.meshletCount ?? 0;
  return {
    model,
    placementOf: model.shared ? placementOfItems(model.shared, model.itemCount) : null,
    libraryVertex: new Int32Array(libraryMeshlets).fill(-1),
    libraryIndex: new Int32Array(libraryMeshlets).fill(-1),
  };
}

/** Where an item's meshlets are: a draw range of its own colour group, or, for
 *  a placed item (`placement` >= 0), one of the shape library. */
interface ItemRange {
  cg: ColorGroup;
  range: number;
  placement: number;
}

function itemRange(src: PackSource, cgIdx: number, range: number, item: number): ItemRange {
  const { shared, colorGroups } = src.model;
  const placement = src.placementOf ? src.placementOf[item] : -1;
  if (!shared || placement < 0) {
    return { cg: colorGroups[cgIdx], range, placement: -1 };
  }
  return { cg: shared.library, range: shared.shape[placement], placement };
}

export function packModelMixed(full: ParsedModel, coarse: ParsedModel | null, useFull: Uint8Array): PackedModel {
  if (coarse && (coarse.itemCount !== full.itemCount || coarse.colorGroups.length !== full.colorGroups.length)) {
    throw new Error('packModelMixed: coarse variant does not match the full parse');
  }

  const drToItem = itemsByDrawRange(full);
  const fullSource = packSource(full);
  const coarseSource = coarse ? packSource(coarse) : null;
  const srcOf = (item: number): PackSource | null => {
    if (useFull[item] === ITEM_DROP) {
      return null;
    }
    return useFull[item] === 1 ? fullSource : coarseSource;
  };

  // sizing pre-pass over each draw range's CHOSEN source; a shared shape's
  // vertices and indices count once, its meshlets once per item
  let totalVerts = 0;
  let totalTris = 0;
  let totalMeshlets = 0;
  const counted = new Map([fullSource, coarseSource].map((s) => [s, new Uint8Array(s?.libraryVertex.length ?? 0)]));
  full.colorGroups.forEach((fcg, cgIdx) => {
    const ccg = coarse?.colorGroups[cgIdx];
    if (ccg && ccg.drawRangeCount !== fcg.drawRangeCount) {
      throw new Error(`packModelMixed: cg ${cgIdx} draw-range count differs between variants`);
    }
    for (let d = 0; d < fcg.drawRangeCount; d++) {
      const item = drToItem[cgIdx][d];
      const src = srcOf(item);
      if (!src) {
        continue;
      }
      const { cg, range, placement } = itemRange(src, cgIdx, d, item);
      const seen = placement < 0 ? null : counted.get(src);
      const start = cg.drMeshletStarts[range];
      const count = cg.drMeshletCounts[range];
      totalMeshlets += count;
      for (let m = start; m < start + count; m++) {
        if (seen?.[m]) {
          continue;
        }
        if (seen) {
          seen[m] = 1;
        }
        totalVerts += cg.descs.getUint32(m * 40 + 8, true);
        totalTris += cg.descs.getUint32(m * 40 + 12, true);
      }
    }
  });

  const positionsQ = new Uint16Array(totalVerts * 4);
  const normalsQ = hasAuthoredNormals(full, coarse) ? new Int16Array(totalVerts * 2) : null;
  const indices8 = allocIndices8(totalTris * 3);
  const cull = new ArrayBuffer(totalMeshlets * MESHLET_STRIDE);
  const cullF = new Float32Array(cull);
  const cullU = new Uint32Array(cull);
  const colors = new ColorTable(full.colorGroups.map((cg) => cg.color));
  const meshletInfo = new ArrayBuffer(totalMeshlets * INFO_STRIDE_WORDS * 4);
  const infoU = new Uint32Array(meshletInfo);
  const infoF = new Float32Array(meshletInfo);
  const itemBounds = emptyItemBounds(full.itemCount);

  let nextVert = 0;
  let nextIndex = 0;
  let meshletIdx = 0;
  let triangleCount = 0;

  /** Copy one meshlet's vertices and indices to the end of the streams. */
  const appendGeometry = (cg: ColorGroup, nrmQ: Int16Array | null, m: number): void => {
    const vOff = cg.descs.getUint32(m * 40, true);
    const tOff = cg.descs.getUint32(m * 40 + 4, true);
    const vCount = cg.descs.getUint32(m * 40 + 8, true);
    const tCount = cg.descs.getUint32(m * 40 + 12, true);
    for (let v = 0; v < vCount; v++) {
      const s = (vOff + v) * 6;
      const dst = (nextVert + v) * 4;
      positionsQ[dst + 0] = cg.positions[s] | (cg.positions[s + 1] << 8);
      positionsQ[dst + 1] = cg.positions[s + 2] | (cg.positions[s + 3] << 8);
      positionsQ[dst + 2] = cg.positions[s + 4] | (cg.positions[s + 5] << 8);
      if (normalsQ && nrmQ) {
        normalsQ[(nextVert + v) * 2] = nrmQ[(vOff + v) * 2];
        normalsQ[(nextVert + v) * 2 + 1] = nrmQ[(vOff + v) * 2 + 1];
      }
    }
    nextVert += vCount;
    indices8.set(cg.tris.subarray(tOff, tOff + tCount * 3), nextIndex);
    nextIndex += tCount * 3;
  };

  full.colorGroups.forEach((fcg, cgIdx) => {
    for (let d = 0; d < fcg.drawRangeCount; d++) {
      const item = drToItem[cgIdx][d];
      const src = srcOf(item);
      if (!src) {
        continue;
      }
      const { cg, range, placement } = itemRange(src, cgIdx, d, item);
      const shared = placement < 0 ? null : src.model.shared;
      const colorEntry = shared ? colors.placed(cgIdx, shared, placement) : cgIdx;
      const nrmQ =
        normalsQ && cg.normals ? new Int16Array(cg.normals.buffer, cg.normals.byteOffset, cg.localVertCount * 2) : null;
      const start = cg.drMeshletStarts[range];
      for (let m = start; m < start + cg.drMeshletCounts[range]; m++) {
        let baseVertex = nextVert;
        let firstIndex = nextIndex;
        if (shared && src.libraryVertex[m] >= 0) {
          baseVertex = src.libraryVertex[m];
          firstIndex = src.libraryIndex[m];
        } else {
          appendGeometry(cg, nrmQ, m);
          if (shared) {
            src.libraryVertex[m] = baseVertex;
            src.libraryIndex[m] = firstIndex;
          }
        }

        const doff = m * 40;
        const tCount = cg.descs.getUint32(doff + 12, true);
        triangleCount += tCount;
        const io = meshletIdx * INFO_STRIDE_WORDS;
        infoF[io + 0] = cg.descs.getFloat32(doff + 16, true);
        infoF[io + 1] = cg.descs.getFloat32(doff + 20, true);
        infoF[io + 2] = cg.descs.getFloat32(doff + 24, true);
        infoU[io + 3] = colorEntry;
        infoF[io + 4] = cg.descs.getFloat32(doff + 28, true);
        infoF[io + 5] = cg.descs.getFloat32(doff + 32, true);
        infoF[io + 6] = cg.descs.getFloat32(doff + 36, true);
        infoU[io + 7] = item;

        const b = m * 12;
        const o = meshletIdx * 9;
        const bounds = cg.bounds;
        if (shared) {
          growPlacedBounds(itemBounds, item, shared, placement, m);
          const min = placePoint(shared, placement, infoF[io], infoF[io + 1], infoF[io + 2]);
          infoF.set(min, io);
          cullF.set(placePoint(shared, placement, bounds[b], bounds[b + 1], bounds[b + 2]), o);
          const axis = rotateByQuaternion(shared.rotation, placement * 4, bounds[b + 7], bounds[b + 8], bounds[b + 9]);
          cullU[o + 4] = packCone(axis[0], axis[1], axis[2], bounds[b + 10]);
        } else {
          growBounds(itemBounds, item, infoF[io], infoF[io + 1], infoF[io + 2]);
          growBounds(
            itemBounds,
            item,
            infoF[io] + infoF[io + 4] * 65535,
            infoF[io + 1] + infoF[io + 5] * 65535,
            infoF[io + 2] + infoF[io + 6] * 65535,
          );
          cullF[o + 0] = bounds[b + 0];
          cullF[o + 1] = bounds[b + 1];
          cullF[o + 2] = bounds[b + 2];
          cullU[o + 4] = packCone(bounds[b + 7], bounds[b + 8], bounds[b + 9], bounds[b + 10]);
        }
        cullF[o + 3] = bounds[b + 3];
        cullU[o + 5] = tCount * 3;
        cullU[o + 6] = firstIndex;
        cullU[o + 7] = cgIdx;
        cullU[o + 8] = baseVertex;
        meshletIdx++;
      }
    }
  });

  return {
    name: full.name,
    boundsMin: full.boundsMin,
    boundsMax: full.boundsMax,
    denseMin: full.denseMin,
    denseMax: full.denseMax,
    normalsQ,
    meshletCount: totalMeshlets,
    triangleCount,
    itemCount: full.itemCount,
    cgCount: full.colorGroups.length,
    positionsQ,
    indices8,
    cull,
    meshletInfo,
    cgColors: colors.toArray(),
    itemBounds,
  };
}

function growBounds(bounds: Float32Array, item: number, x: number, y: number, z: number): void {
  const o = item * 6;
  bounds[o] = Math.min(bounds[o], x);
  bounds[o + 1] = Math.min(bounds[o + 1], y);
  bounds[o + 2] = Math.min(bounds[o + 2], z);
  bounds[o + 3] = Math.max(bounds[o + 3], x);
  bounds[o + 4] = Math.max(bounds[o + 4], y);
  bounds[o + 5] = Math.max(bounds[o + 5], z);
}

/** Grow a placed item's world box by library meshlet `m`. A turned meshlet's
 *  own box would come out too large, so that case goes through its vertices. */
function growPlacedBounds(
  bounds: Float32Array,
  item: number,
  shared: SharedShapes,
  placement: number,
  m: number,
): void {
  const { descs, positions } = shared.library;
  const f = (word: number) => descs.getFloat32(m * 40 + word * 4, true);
  const min = [f(4), f(5), f(6)];
  const scale = [f(7), f(8), f(9)];
  const grow = (qx: number, qy: number, qz: number) => {
    const p = placePoint(shared, placement, min[0] + qx * scale[0], min[1] + qy * scale[1], min[2] + qz * scale[2]);
    growBounds(bounds, item, p[0], p[1], p[2]);
  };
  if (isUnrotated(shared, placement)) {
    grow(0, 0, 0);
    grow(65535, 65535, 65535);
    return;
  }
  const first = descs.getUint32(m * 40, true);
  const count = descs.getUint32(m * 40 + 8, true);
  for (let v = first; v < first + count; v++) {
    const s = v * 6;
    grow(
      positions[s] | (positions[s + 1] << 8),
      positions[s + 2] | (positions[s + 3] << 8),
      positions[s + 4] | (positions[s + 5] << 8),
    );
  }
}

export function packModel(model: ParsedModel): PackedModel {
  if (model.shared) {
    return packModelMixed(model, null, new Uint8Array(model.itemCount).fill(1));
  }
  let totalVerts = 0,
    totalTris = 0,
    totalMeshlets = 0;
  for (const cg of model.colorGroups) {
    totalVerts += cg.localVertCount;
    totalMeshlets += cg.meshletCount;
    // exact triangle count from the descs, not the triByteCount upper bound:
    // one u32 read per meshlet here saves allocating the whole index buffer
    // too large and copying the used part out of it at the end
    for (let m = 0; m < cg.meshletCount; m++) {
      totalTris += cg.descs.getUint32(m * 40 + 12, true);
    }
  }

  const positionsQ = new Uint16Array(totalVerts * 4);
  // normals are all-or-nothing per file (cook.ts) — pack only when every CG has them
  const withNormals = hasAuthoredNormals(model, null);
  const normalsQ = withNormals ? new Int16Array(totalVerts * 2) : null;
  const indices8 = allocIndices8(totalTris * 3);
  const cull = new ArrayBuffer(totalMeshlets * MESHLET_STRIDE);
  const cullF = new Float32Array(cull);
  const cullU = new Uint32Array(cull);
  const cgColors = new Float32Array(model.colorGroups.length * 4);
  const meshletInfo = new ArrayBuffer(totalMeshlets * INFO_STRIDE_WORDS * 4);
  const infoU = new Uint32Array(meshletInfo);
  const infoF = new Float32Array(meshletInfo);

  const drToItem = itemsByDrawRange(model);
  const itemBounds = emptyItemBounds(model.itemCount);
  // meshlet -> item lookup while packing (mirrors the meshletInfo fill below)
  const meshletItem = new Uint32Array(model.colorGroups.reduce((n, cg) => n + cg.meshletCount, 0));

  let vertBase = 0,
    indexPos = 0,
    meshletIdx = 0;
  let triangleCount = 0;

  model.colorGroups.forEach((cg, cgIdx) => {
    cgColors.set(cg.color, cgIdx * 4);
    const cgFirstMeshlet = meshletIdx;

    // meshlet -> dense item (draw ranges are contiguous meshlet spans)
    for (let d = 0; d < cg.drawRangeCount; d++) {
      const item = drToItem[cgIdx][d];
      const start = cgFirstMeshlet + cg.drMeshletStarts[d];
      for (let k = 0; k < cg.drMeshletCounts[d]; k++) {
        const o = (start + k) * INFO_STRIDE_WORDS;
        infoU[o + 3] = cgIdx;
        infoU[o + 7] = item;
        meshletItem[start + k] = item;
      }
    }

    const posQ = cg.positions;
    const nrmQ =
      normalsQ && cg.normals ? new Int16Array(cg.normals.buffer, cg.normals.byteOffset, cg.localVertCount * 2) : null;
    for (let m = 0; m < cg.meshletCount; m++) {
      const d = m * 40;
      const vOff = cg.descs.getUint32(d + 0, true);
      const tOff = cg.descs.getUint32(d + 4, true);
      const vCount = cg.descs.getUint32(d + 8, true);
      const tCount = cg.descs.getUint32(d + 12, true);

      const meshletBase = vertBase + vOff;
      for (let v = 0; v < vCount; v++) {
        const src = (vOff + v) * 6;
        const dst = (meshletBase + v) * 4;
        positionsQ[dst + 0] = posQ[src] | (posQ[src + 1] << 8);
        positionsQ[dst + 1] = posQ[src + 2] | (posQ[src + 3] << 8);
        positionsQ[dst + 2] = posQ[src + 4] | (posQ[src + 5] << 8);
        if (normalsQ && nrmQ) {
          normalsQ[(meshletBase + v) * 2] = nrmQ[(vOff + v) * 2];
          normalsQ[(meshletBase + v) * 2 + 1] = nrmQ[(vOff + v) * 2 + 1];
        }
      }
      // dequant AABB into meshlet_info for the vertex shader
      const io = meshletIdx * INFO_STRIDE_WORDS;
      infoF[io + 0] = cg.descs.getFloat32(d + 16, true);
      infoF[io + 1] = cg.descs.getFloat32(d + 20, true);
      infoF[io + 2] = cg.descs.getFloat32(d + 24, true);
      infoF[io + 4] = cg.descs.getFloat32(d + 28, true);
      infoF[io + 5] = cg.descs.getFloat32(d + 32, true);
      infoF[io + 6] = cg.descs.getFloat32(d + 36, true);

      // grow the owning item's AABB by this meshlet's dequant box
      {
        const it = meshletItem[meshletIdx] * 6;
        const mnx = infoF[io + 0],
          mny = infoF[io + 1],
          mnz = infoF[io + 2];
        const mxx = mnx + infoF[io + 4] * 65535;
        const mxy = mny + infoF[io + 5] * 65535;
        const mxz = mnz + infoF[io + 6] * 65535;
        if (mnx < itemBounds[it]) {
          itemBounds[it] = mnx;
        }
        if (mny < itemBounds[it + 1]) {
          itemBounds[it + 1] = mny;
        }
        if (mnz < itemBounds[it + 2]) {
          itemBounds[it + 2] = mnz;
        }
        if (mxx > itemBounds[it + 3]) {
          itemBounds[it + 3] = mxx;
        }
        if (mxy > itemBounds[it + 4]) {
          itemBounds[it + 4] = mxy;
        }
        if (mxz > itemBounds[it + 5]) {
          itemBounds[it + 5] = mxz;
        }
      }

      const firstIndex = indexPos;
      // meshlet-local u8 indices; baseVertex in the draw record
      indices8.set(cg.tris.subarray(tOff, tOff + tCount * 3), indexPos);
      indexPos += tCount * 3;
      triangleCount += tCount;

      // MeshletBounds in the file: center[3] radius apex[3] axis[3] cutoff
      // (f32 each). GPU record (36 B): center+radius f32, cone packed s8x4
      // [axis.xyz, cutoff] — the apex is dropped; the cull shader uses the
      // conservative apex-free meshopt cone test (center/radius based).
      const b = m * 12;
      const o = meshletIdx * 9;
      cullF[o + 0] = cg.bounds[b + 0]; // center
      cullF[o + 1] = cg.bounds[b + 1];
      cullF[o + 2] = cg.bounds[b + 2];
      cullF[o + 3] = cg.bounds[b + 3]; // radius
      cullU[o + 4] = packCone(cg.bounds[b + 7], cg.bounds[b + 8], cg.bounds[b + 9], cg.bounds[b + 10]);
      cullU[o + 5] = tCount * 3; // index_count
      cullU[o + 6] = firstIndex;
      cullU[o + 7] = cgIdx;
      cullU[o + 8] = meshletBase; // base_vertex for the draw record
      meshletIdx++;
    }

    vertBase += cg.localVertCount;
  });

  return {
    name: model.name,
    boundsMin: model.boundsMin,
    denseMin: model.denseMin,
    denseMax: model.denseMax,
    boundsMax: model.boundsMax,
    normalsQ,
    meshletCount: totalMeshlets,
    triangleCount,
    itemCount: model.itemCount,
    cgCount: model.colorGroups.length,
    positionsQ,
    indices8,
    cull,
    meshletInfo,
    cgColors,
    itemBounds,
  };
}
