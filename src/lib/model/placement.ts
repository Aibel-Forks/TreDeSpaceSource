// Placed items (CADM v10): an item drawn from a shared shape. World position =
// rotation * shape-local position + translation. Everything the cull and the
// CPU need is brought to world space at pack time; only the vertex decode
// applies the rotation, which it finds behind the item's colour.
import type { SharedShapes } from './format';

type Vec3 = [number, number, number];

const IDENTITY_ROTATION: readonly number[] = [0, 0, 0, 1];
/** Floats per colour-table entry (vec4f). */
const ENTRY_FLOATS = 4;

/** Rotate `v` by the unit quaternion at `q[qo..qo+3]` (x, y, z, w). Mirrors
 *  `rotate_placed` in shaders/scene.ts. */
export function rotateByQuaternion(q: ArrayLike<number>, qo: number, x: number, y: number, z: number): Vec3 {
  const qx = q[qo];
  const qy = q[qo + 1];
  const qz = q[qo + 2];
  const qw = q[qo + 3];
  const tx = 2 * (qy * z - qz * y);
  const ty = 2 * (qz * x - qx * z);
  const tz = 2 * (qx * y - qy * x);
  return [x + qw * tx + (qy * tz - qz * ty), y + qw * ty + (qz * tx - qx * tz), z + qw * tz + (qx * ty - qy * tx)];
}

/** A shape-local point of placement `p` in world space. */
export function placePoint(s: SharedShapes, p: number, x: number, y: number, z: number): Vec3 {
  const r = rotateByQuaternion(s.rotation, p * 4, x, y, z);
  return [r[0] + s.translation[p * 3], r[1] + s.translation[p * 3 + 1], r[2] + s.translation[p * 3 + 2]];
}

/** Dense item -> its placement, or -1 for an item with triangles of its own. */
export function placementOfItems(s: SharedShapes, itemCount: number): Int32Array {
  const out = new Int32Array(itemCount).fill(-1);
  for (let p = 0; p < s.item.length; p++) {
    out[s.item[p]] = p;
  }
  return out;
}

/** The rotation a packed meshlet is drawn with, as an offset into `cgColors`,
 *  or -1 for a meshlet stored in world space. `colorEntry` is the meshlet
 *  info's colour index, `cg` the cull record's colour group: a placed meshlet
 *  is one whose colour comes from an entry of its own. */
export function rotationOffset(colorEntry: number, cg: number): number {
  return colorEntry === cg ? -1 : (colorEntry + 1) * ENTRY_FLOATS;
}

/**
 * The model's colour table: one entry per colour group, then for every
 * distinct (group, rotation) in use a pair of entries, colour and quaternion.
 * A model without placed items gets exactly its colour groups.
 */
export class ColorTable {
  private readonly groups: readonly (readonly number[])[];
  private readonly extra: number[] = [];
  private readonly entryOf = new Map<string, number>();

  constructor(groups: readonly (readonly number[])[]) {
    this.groups = groups;
  }

  /** The colour entry for an item of group `cg` placed by placement `p`. */
  placed(cg: number, s: SharedShapes, p: number): number {
    const q = s.rotation.subarray(p * 4, p * 4 + 4);
    const key = `${cg},${q[0]},${q[1]},${q[2]},${q[3]}`;
    const known = this.entryOf.get(key);
    if (known !== undefined) {
      return known;
    }
    const entry = this.groups.length + this.extra.length / ENTRY_FLOATS;
    this.extra.push(...this.groups[cg], ...q);
    this.entryOf.set(key, entry);
    return entry;
  }

  toArray(): Float32Array {
    const out = new Float32Array(this.groups.length * ENTRY_FLOATS + this.extra.length);
    this.groups.forEach((c, i) => {
      out.set(c, i * ENTRY_FLOATS);
    });
    out.set(this.extra, this.groups.length * ENTRY_FLOATS);
    return out;
  }
}

/** Whether a placement only moves the shape, so boxes stay axis-aligned. */
export function isUnrotated(s: SharedShapes, p: number): boolean {
  return IDENTITY_ROTATION.every((v, k) => s.rotation[p * 4 + k] === v);
}
