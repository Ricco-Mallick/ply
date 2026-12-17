// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
/* Lining the phone up with the twin. Pure maths, no DOM, unit-tested in test/arnav.test.mts.

   Two ways in, the same ones real indoor AR products use when they have no visual positioning service:
   - World AR (WebXR on Android): the phone tracks itself in metres, so a few points the user aims at on the floor
     (a room corner, the floor under the blackboard) give matched pairs. A least-squares 2D similarity over all of
     them (Umeyama's closed form, here written with complex numbers) turns phone space into twin space, and its
     scale also corrects the twin's own scale error. Each point keeps its residual, so a bad aim shows and can be redone.
   - Compass AR (iPhone, any phone without WebXR): no positional tracking, only the gyro's heading. Standing still and
     pointing at three or more known things gives three bearings; finding the spot those bearings agree from is the
     surveyor's three-point resection. Unknowns: x, z and the gyro's heading offset.

   Floor plane: (x, z) metres. Headings use the viewer's convention: yaw 0 looks down -z, yaw = atan2(-dx, -dz). */

export type V2 = [number, number];

export interface Fit {
  /** twin metres per phone metre */
  scale: number;
  /** cos and sin of the turn, times scale (twin = [c x - n z, n x + c z] + t) */
  c: number; n: number; tx: number; tz: number;
  toTwin: (p: V2) => V2;
  toAr: (q: V2) => V2;
  /** per input pair, how far (twin metres) the fitted point lands from the target */
  residuals: number[];
  rms: number;
}

export function makeFit(c: number, n: number, tx: number, tz: number, residuals: number[] = []): Fit {
  const s2 = c * c + n * n, scale = Math.sqrt(s2);
  const toTwin = (p: V2): V2 => [c * p[0] - n * p[1] + tx, n * p[0] + c * p[1] + tz];
  const toAr = (q: V2): V2 => { const x = q[0] - tx, z = q[1] - tz; return [(c * x + n * z) / s2, (-n * x + c * z) / s2]; };
  const rms = residuals.length ? Math.sqrt(residuals.reduce((a, r) => a + r * r, 0) / residuals.length) : 0;
  return { scale, c, n, tx, tz, toTwin, toAr, residuals, rms };
}

export const identityFit = () => makeFit(1, 0, 0, 0);

/** Least-squares similarity from phone floor points to twin floor points (2 or more pairs). With `rigid` the scale is
    held at 1. Null when the points are too close together to fix a turn. */
export function fitSimilarity(ar: V2[], twin: V2[], rigid = false): Fit | null {
  const n = Math.min(ar.length, twin.length); if (n < 2) return null;
  let ax = 0, az = 0, bx = 0, bz = 0;
  for (let i = 0; i < n; i++) { ax += ar[i][0]; az += ar[i][1]; bx += twin[i][0]; bz += twin[i][1]; }
  ax /= n; az /= n; bx /= n; bz /= n;
  // c = sum(conj(a') b') / sum |a'|^2, with a point (x, z) read as x + i z
  let re = 0, im = 0, aa = 0;
  for (let i = 0; i < n; i++) {
    const x = ar[i][0] - ax, z = ar[i][1] - az, u = twin[i][0] - bx, v = twin[i][1] - bz;
    re += x * u + z * v; im += x * v - z * u; aa += x * x + z * z;
  }
  if (aa < 1e-4) return null;
  let c = re / aa, s = im / aa;
  if (rigid) { const k = Math.hypot(c, s); if (k < 1e-9) return null; c /= k; s /= k; }
  const tx = bx - (c * ax - s * az), tz = bz - (s * ax + c * az);
  const f = makeFit(c, s, tx, tz);
  const res = ar.slice(0, n).map((p, i) => { const q = f.toTwin(p); return Math.hypot(q[0] - twin[i][0], q[1] - twin[i][1]); });
  return makeFit(c, s, tx, tz, res);
}

/** The 4x4 column-major matrix (three.js Matrix4.fromArray order) that takes twin space to phone space, with the twin's
    floor at `twinFloorY` landing on the phone's floor at `arFloorY`. */
export function arFromTwinMatrix(f: Fit, twinFloorY: number, arFloorY: number): number[] {
  const s2 = f.scale * f.scale, c = f.c / s2, n = -f.n / s2, k = 1 / f.scale;  // inverse similarity: turn back, shrink
  const o = f.toAr([0, 0]);
  return [c, 0, n, 0, 0, k, 0, 0, -n, 0, c, 0, o[0], arFloorY - k * twinFloorY, o[1], 1];
}

export const wrap = (a: number) => { while (a > Math.PI) a -= 2 * Math.PI; while (a < -Math.PI) a += 2 * Math.PI; return a; };
export const yawTo = (from: V2, to: V2) => Math.atan2(-(to[0] - from[0]), -(to[1] - from[1]));

/** One photo line-up: where the phone stood and which way it faced (phone space) when its live picture matched a
    photo whose camera is known in the twin. */
export interface PoseMatch { ar: V2; arYaw: number; twin: V2; twinYaw: number }

/** Phone space to twin space from photo matches. Each match fixes the turn and the shift on its own; several are
    averaged (the turn as a circular mean). Scale is held at 1: the twin is in metres and the phone tracks in metres.
    `turnDeg` says how far the matches disagree on the turn, `residuals` how far on position. */
export function fitFromPoses(m: PoseMatch[]): (Fit & { turnDeg: number }) | null {
  if (!m.length) return null;
  // twin heading = phone heading - phi (see ArNav.twinYaw), so each match says phi = arYaw - twinYaw
  let sx = 0, sz = 0; const e = m.map(k => wrap(k.arYaw - k.twinYaw)); for (const a of e) { sx += Math.cos(a); sz += Math.sin(a); }
  const phi = Math.atan2(sz, sx), c = Math.cos(phi), n = Math.sin(phi);
  let tx = 0, tz = 0; for (const k of m) { tx += k.twin[0] - (c * k.ar[0] - n * k.ar[1]); tz += k.twin[1] - (n * k.ar[0] + c * k.ar[1]); }
  tx /= m.length; tz /= m.length;
  const f0 = makeFit(c, n, tx, tz);
  const res = m.map(k => { const q = f0.toTwin(k.ar); return Math.hypot(q[0] - k.twin[0], q[1] - k.twin[1]); });
  return { ...makeFit(c, n, tx, tz, res), turnDeg: Math.max(...e.map(a => Math.abs(wrap(a - phi)))) * 180 / Math.PI };
}

export interface Resection { pos: V2; offset: number; rms: number; residualsDeg: number[] }

/** Three-point resection: where must the phone stand so that the measured device headings `yaws` (radians, any
    zero) point at `targets`? Returns the spot, the offset to add to a device heading to get a twin heading, and how
    well the bearings agree. `free(x, z)` limits the search to where a person can stand (the walkable grid).
    A coarse grid search, then a finer one around the best spot: robust, no starting guess, a few ms for a classroom. */
export function resect(yaws: number[], targets: V2[], box: { min: V2; max: V2 }, free: (x: number, z: number) => boolean = () => true): Resection | null {
  const n = Math.min(yaws.length, targets.length); if (n < 3) return null;
  const cost = (x: number, z: number) => {
    // the best offset for this spot is the circular mean of (true bearing - measured)
    let sx = 0, sz = 0; const d: number[] = [];
    for (let i = 0; i < n; i++) {
      const dx = targets[i][0] - x, dz = targets[i][1] - z; if (dx * dx + dz * dz < .25) return null; // standing on a target
      const e = wrap(yawTo([x, z], targets[i]) - yaws[i]); d.push(e); sx += Math.cos(e); sz += Math.sin(e);
    }
    const off = Math.atan2(sz, sx); let c = 0; const r = d.map(e => wrap(e - off)); for (const e of r) c += e * e;
    return { off, c, r };
  };
  let best: { x: number; z: number; off: number; c: number; r: number[] } | null = null;
  const scan = (x0: number, x1: number, z0: number, z1: number, step: number, mustBeFree: boolean) => {
    for (let x = x0; x <= x1 + 1e-9; x += step) for (let z = z0; z <= z1 + 1e-9; z += step) {
      if (mustBeFree && !free(x, z)) continue;
      const k = cost(x, z); if (k && (!best || k.c < best.c)) best = { x, z, ...k };
    }
  };
  scan(box.min[0], box.max[0], box.min[1], box.max[1], .2, true);
  if (!best) scan(box.min[0], box.max[0], box.min[1], box.max[1], .2, false);
  for (const step of [.05, .0125]) { const b = best as { x: number; z: number } | null; if (!b) break; scan(b.x - 4 * step, b.x + 4 * step, b.z - 4 * step, b.z + 4 * step, step, false); }
  const b = best as { x: number; z: number; off: number; c: number; r: number[] } | null; if (!b) return null;
  return { pos: [b.x, b.z], offset: b.off, rms: Math.sqrt(b.c / n) * 180 / Math.PI, residualsDeg: b.r.map(e => e * 180 / Math.PI) };
}

/** Pick `k` targets spread as far apart as possible (greedy farthest point), the first one nearest `near` if given. */
export function spread<T extends { x: number; z: number }>(items: T[], k: number, near?: V2): T[] {
  if (items.length <= k) return items.slice();
  const out: T[] = [];
  let first = 0;
  if (near) { let bd = Infinity; items.forEach((t, i) => { const d = Math.hypot(t.x - near[0], t.z - near[1]); if (d < bd) { bd = d; first = i; } }); }
  else { let bd = -1; items.forEach((t, i) => { const d = Math.hypot(t.x, t.z); if (d > bd) { bd = d; first = i; } }); }
  out.push(items[first]);
  while (out.length < k) {
    let bi = -1, bd = -1;
    items.forEach((t, i) => { if (out.includes(t)) return; const d = Math.min(...out.map(o => Math.hypot(t.x - o.x, t.z - o.z))); if (d > bd) { bd = d; bi = i; } });
    if (bi < 0) break; out.push(items[bi]);
  }
  return out;
}
