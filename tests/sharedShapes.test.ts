// Shared shapes (CADM v11): the same RVM imported with and without "Share
// repeated parts" must show the same model. Runs the committed RVM wasm, then
// decodes the packed GPU buffers the way the vertex shaders do
// (shaders/scene.ts placed_rotation / rotate_placed).
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { beforeAll, describe, expect, it } from 'vitest';
import { type ParsedModel, parseModel, type SharedShapes } from '../src/lib/model/format';
import {
  estimateItemFullBytes,
  ITEM_DROP,
  type PackedModel,
  packModel,
  packModelMixed,
  sharedShapeCosts,
} from '../src/lib/model/pack';
import { rotateByQuaternion, rotationOffset } from '../src/lib/model/placement';
import { exportApi } from '../src/lib/modeldb/apiExport';
import { modelsApi } from '../src/lib/modeldb/apiModels';
import { renderVpWgsl, renderWgsl } from '../src/lib/render/shaders';
import * as rvmWasm from '../src/lib/rvm2glb/wasm/rvm_wasm.js';

type Vec3 = [number, number, number];
type Variants = Readonly<{ full: ArrayBuffer; coarse: ArrayBuffer }>;

const ROOT = resolve(import.meta.dirname, '..');
const SAMPLE = 'HA-SAFE.RVM';
/** The cooker's limit for a copy plus quantization and f32 world rounding. */
const MAX_ERROR_M = 0.003;
const SIZING = { indexBytesPerTriangle: 3, meshletBytes: 0 };

let baked: ParsedModel;
let shared: ParsedModel;
let sharedCoarse: ParsedModel;
let bakedFile: Variants;
let sharedFile: Variants;

function convert(shareRepeats: boolean): Variants {
  const input = new Uint8Array(readFileSync(resolve(ROOT, 'convertSamples/rvm', SAMPLE)));
  const files = new Map<string, Uint8Array[]>();
  const names: string[] = [];
  const io = {
    size: () => input.length,
    read: (offset: number, len: number) => input.slice(offset, offset + len),
    open: (name: string) => {
      files.set(name, []);
      return names.push(name);
    },
    write: (handle: number, bytes: Uint8Array) => files.get(names[handle - 1])?.push(bytes.slice()),
    close: () => {},
    progress: () => {},
  };
  const o = new rvmWasm.Options();
  o.share_repeats = shareRepeats;
  rvmWasm.convert_streaming_tdp(io, o, SAMPLE, false, true);
  const bytesOf = (pattern: RegExp): ArrayBuffer => {
    const name = names.find((n) => pattern.test(n));
    const chunks = files.get(name ?? '') ?? [];
    const out = new Uint8Array(chunks.reduce((n, c) => n + c.length, 0));
    let at = 0;
    for (const c of chunks) {
      out.set(c, at);
      at += c.length;
    }
    return out.buffer;
  };
  return { coarse: bytesOf(/\.coarse\.tdp$/), full: bytesOf(/(?<!\.coarse)\.tdp$/) };
}

/** World-space triangle corners of every packed meshlet, grouped by item. */
function decodeItems(p: PackedModel): Vec3[][] {
  const cull = new Uint32Array(p.cull);
  const infoU = new Uint32Array(p.meshletInfo);
  const infoF = new Float32Array(p.meshletInfo);
  const items: Vec3[][] = Array.from({ length: p.itemCount }, () => []);
  for (let m = 0; m < p.meshletCount; m++) {
    items[infoU[m * 8 + 7]].push(...decodeMeshlet(p, cull, infoU, infoF, m));
  }
  return items;
}

function decodeMeshlet(p: PackedModel, cull: Uint32Array, infoU: Uint32Array, infoF: Float32Array, m: number): Vec3[] {
  const entry = infoU[m * 8 + 3];
  const rotation = entry < p.cgCount ? [0, 0, 0, 1] : p.cgColors.subarray(entry * 4 + 4, entry * 4 + 8);
  const out: Vec3[] = [];
  for (let k = 0; k < cull[m * 9 + 5]; k++) {
    const v = (cull[m * 9 + 8] + p.indices8[cull[m * 9 + 6] + k]) * 4;
    const q = [0, 1, 2].map((a) => p.positionsQ[v + a] * infoF[m * 8 + 4 + a]);
    const r = rotateByQuaternion(rotation, 0, q[0], q[1], q[2]);
    out.push([infoF[m * 8] + r[0], infoF[m * 8 + 1] + r[1], infoF[m * 8 + 2] + r[2]]);
  }
  return out;
}

/** The shared shapes of the file imported with sharing on. */
function sharedShapes(): SharedShapes {
  if (!shared.shared) {
    throw new Error('nothing was shared');
  }

  return shared.shared;
}

const distance = (a: Vec3, b: Vec3): number => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

/** Largest distance from a corner of `a` to the nearest one of `b`. */
function oneSided(a: Vec3[], b: Vec3[]): number {
  let worst = 0;
  for (const p of a) {
    let best = Infinity;
    for (const q of b) {
      best = Math.min(best, distance(p, q));
    }
    worst = Math.max(worst, best);
  }
  return worst;
}

beforeAll(async () => {
  rvmWasm.initSync({
    module: new Uint8Array(readFileSync(resolve(ROOT, 'src/lib/rvm2glb/wasm/rvm_wasm_bg.wasm'))),
  });
  bakedFile = convert(false);
  sharedFile = convert(true);
  baked = await parseModel('baked', bakedFile.full);
  shared = await parseModel('shared', sharedFile.full);
  sharedCoarse = await parseModel('coarse', sharedFile.coarse);
});

describe('v11 file', () => {
  it('has shared shapes and otherwise the tables of the unshared file', () => {
    expect(baked.shared).toBeNull();
    expect(shared.shared?.item.length).toBeGreaterThan(baked.itemCount / 2);
    expect(sharedFile.full.byteLength).toBeLessThan(bakedFile.full.byteLength);
    expect(shared.colorGroups.map((cg) => cg.color)).toEqual(baked.colorGroups.map((cg) => cg.color));
    expect(shared.itemToCg).toEqual(baked.itemToCg);
    expect(shared.itemToDr).toEqual(baked.itemToDr);
    expect(shared.hierarchy).toEqual(baked.hierarchy);
    expect(shared.cells).toEqual(baked.cells);
    expect(sharedCoarse.shared?.item).toEqual(shared.shared?.item);
    expect(sharedCoarse.shared?.rotation).toEqual(shared.shared?.rotation);
  });

  it('still reads the unreleased v10, whose placement table was not compressed', async () => {
    const { item, shape, rotation, translation } = sharedShapes();
    const v10 = new Uint8Array(sharedFile.full.byteLength + item.length * 36);
    v10.set(new Uint8Array(sharedFile.full));
    const dv = new DataView(v10.buffer);
    dv.setUint32(4, 10, true);
    dv.setBigUint64(256, BigInt(sharedFile.full.byteLength), true);
    dv.setUint32(268, shared.colorGroups.length, true);
    for (let p = 0; p < item.length; p++) {
      const o = sharedFile.full.byteLength + p * 36;
      dv.setUint32(o, item[p], true);
      dv.setUint32(o + 4, shape[p], true);
      rotation.subarray(p * 4, p * 4 + 4).forEach((v, k) => {
        dv.setFloat32(o + 8 + k * 4, v, true);
      });
      translation.subarray(p * 3, p * 3 + 3).forEach((v, k) => {
        dv.setFloat32(o + 24 + k * 4, v, true);
      });
    }

    const old = await parseModel('v10', v10.buffer);
    expect(old.shared).toEqual(shared.shared);
    expect(old.itemToDr).toEqual(shared.itemToDr);
  });
});

describe('packed shared shapes', () => {
  it('decode to the triangles of the unshared import, item by item', () => {
    const [a, b] = [packModel(baked), packModel(shared)];
    expect(b.meshletCount).toBeGreaterThan(0);
    expect(b.triangleCount).toBe(a.triangleCount);
    expect(b.positionsQ.length).toBeLessThan(a.positionsQ.length * 0.7);
    const [own, now] = [decodeItems(a), decodeItems(b)];
    for (let i = 0; i < a.itemCount; i++) {
      expect(now[i].length, `item ${i}`).toBe(own[i].length);
      expect(Math.max(oneSided(own[i], now[i]), oneSided(now[i], own[i])), `item ${i}`).toBeLessThan(MAX_ERROR_M);
    }
    for (let k = 0; k < a.itemBounds.length; k++) {
      expect(Math.abs(b.itemBounds[k] - a.itemBounds[k])).toBeLessThan(MAX_ERROR_M);
    }
  });

  it('turns shapes, not only moves them', () => {
    const rotation = shared.shared?.rotation ?? new Float32Array();
    expect(rotation.some((v, k) => k % 4 !== 3 && Math.abs(v) > 0.1)).toBe(true);
  });

  it('keeps cull spheres and cones around the placed triangles', () => {
    const p = packModel(shared);
    const cull = new Uint32Array(p.cull);
    const cullF = new Float32Array(p.cull);
    const cones = new Int8Array(p.cull);
    const [infoU, infoF] = [new Uint32Array(p.meshletInfo), new Float32Array(p.meshletInfo)];
    let coned = 0;
    for (let m = 0; m < p.meshletCount; m++) {
      const corners = decodeMeshlet(p, cull, infoU, infoF, m);
      const center: Vec3 = [cullF[m * 9], cullF[m * 9 + 1], cullF[m * 9 + 2]];
      for (const c of corners) {
        expect(distance(c, center)).toBeLessThan(cullF[m * 9 + 3] + MAX_ERROR_M);
      }
      const [x, y, z, cutoff] = [0, 1, 2, 3].map((k) => cones[m * 36 + 16 + k] / 127);
      if (cutoff >= 1) {
        continue;
      }
      coned++;
      // meshoptimizer: every normal is within acos(sqrt(1 - cutoff²)) of the axis
      const least = Math.sqrt(1 - cutoff * cutoff);
      for (let t = 0; t < corners.length; t += 3) {
        const [e, f] = [1, 2].map((k) => corners[t + k].map((v, a) => v - corners[t][a]));
        const n = [e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]];
        const len = Math.hypot(n[0], n[1], n[2]);
        if (len > 1e-3) {
          expect((n[0] * x + n[1] * y + n[2] * z) / len).toBeGreaterThan(least - 0.05);
        }
      }
    }
    expect(coned).toBeGreaterThan(0);
  });

  it('puts rotations behind the colour groups, which stay as they were', () => {
    const [a, b] = [packModel(baked), packModel(shared)];
    expect(a.cgColors.length).toBe(a.cgCount * 4);
    expect(b.cgColors.subarray(0, a.cgColors.length)).toEqual(a.cgColors);
    const [cull, info] = [new Uint32Array(b.cull), new Uint32Array(b.meshletInfo)];
    for (let m = 0; m < b.meshletCount; m++) {
      const [entry, cg] = [info[m * 8 + 3], cull[m * 9 + 7]];
      expect(rotationOffset(entry, cg) >= 0).toBe(entry >= b.cgCount);
      // a placed item shows its own group's colour
      expect(b.cgColors.subarray(entry * 4, entry * 4 + 4)).toEqual(b.cgColors.subarray(cg * 4, cg * 4 + 4));
    }
  });
});

describe('mixed residency with shared shapes', () => {
  it('stores a shape once per detail level and only while an item uses it', () => {
    const n = shared.itemCount;
    const allFull = packModelMixed(shared, sharedCoarse, new Uint8Array(n).fill(1));
    expect(allFull.positionsQ).toEqual(packModel(shared).positionsQ);
    const none = packModelMixed(shared, sharedCoarse, new Uint8Array(n).fill(ITEM_DROP));
    expect(none.positionsQ.length + none.indices8.length + none.meshletCount).toBe(0);

    const half = new Uint8Array(n).map((_, i) => i % 2);
    const mixed = decodeItems(packModelMixed(shared, sharedCoarse, half));
    const [full, coarse] = [decodeItems(allFull), decodeItems(packModel(sharedCoarse))];
    for (let i = 0; i < n; i++) {
      expect(mixed[i]).toEqual(half[i] ? full[i] : coarse[i]);
    }
  });

  it('estimates what the pack really holds', () => {
    const items = estimateItemFullBytes(shared, false, SIZING);
    const costs = sharedShapeCosts(shared, false, SIZING);
    const p = packModel(shared);
    const total = [...items, ...(costs?.bytes ?? [])].reduce((a, b) => a + b, 0);
    // the index stream is padded to whole words
    const held = p.positionsQ.byteLength + p.indices8.byteLength;
    expect(total).toBeLessThanOrEqual(held);
    expect(total).toBeGreaterThan(held - 4);
  });
});

describe('export of a model with shared shapes', () => {
  it('writes the same triangles as the unshared import', async () => {
    const corners: Vec3[][] = [];
    for (const [i, file] of [bakedFile, sharedFile].entries()) {
      await modelsApi.addModel(`m${i}`, file.full.slice(0));
      const { roots, tris } = await exportApi.decodeExportTree('merged', [{ model: i, tdp: file.full.slice(0) }]);
      const prims = roots.flatMap((r) => r.primitives ?? []);
      expect(tris).toBe(packModel(baked).triangleCount);
      const box = [0, 1, 2].flatMap((k) => [
        Math.min(...prims.map((p) => p.min[k])),
        Math.max(...prims.map((p) => p.max[k])),
      ]);
      corners.push([box.slice(0, 3) as Vec3, box.slice(3) as Vec3]);
    }
    expect(distance(corners[0][0], corners[1][0])).toBeLessThan(MAX_ERROR_M);
    expect(distance(corners[0][1], corners[1][1])).toBeLessThan(MAX_ERROR_M);
  });
});

describe('vertex shaders', () => {
  it('rotate every placed quantity', () => {
    for (const wgsl of [renderWgsl(true), renderVpWgsl()]) {
      expect(wgsl).toContain('let rot = placed_rotation(info.cg);');
      // position, blend-split centre and authored normal
      expect(wgsl.match(/= rotate_placed\(rot, /g)).toHaveLength(3);
      expect(wgsl).not.toMatch(/aabb_min \+ (q|vec3f)/);
    }
    // the unused float variant has no per-meshlet box to rotate
    expect(renderWgsl(false)).not.toContain('placed_rotation(info');
  });
});
