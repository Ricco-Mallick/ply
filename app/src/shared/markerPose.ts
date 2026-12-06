// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
/* Printed anchor marker maths (no dependencies, unit-tested in app/test/markerPose.test.mts).
   Frames, all right-handed, metres:
   - marker: origin at the square's centre, x along the top edge left to right as printed, y up the sheet, z out of
     the printed face (pipeline plypipe.marker.pose uses the same axes);
   - camera: OpenGL (x right, y up, looking down -z), as WebXR's view.transform;
   - twin: the pipeline's scene frame (+y up, floor y = 0); XR: WebXR 'local-floor' (+y up, floor y = 0).
   Matrices are 4x4 column-major number[16], like three.js and WebXR. */

export type M4 = number[];
export interface Px { x: number; y: number }
export interface K { fx: number; fy: number; cx: number; cy: number }

export const ident = (): M4 => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
export function mul(a: M4, b: M4): M4 {
  const o = new Array(16).fill(0);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = s; }
  return o;
}
/** Inverse of a rigid transform (rotation + translation). */
export function invRigid(m: M4): M4 {
  const o = ident();
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) o[c * 4 + r] = m[r * 4 + c];
  for (let r = 0; r < 3; r++) o[12 + r] = -(o[r] * m[12] + o[4 + r] * m[13] + o[8 + r] * m[14]);
  return o;
}
export function fromRT(R: number[][], t: number[]): M4 {  // R rows
  return [R[0][0], R[1][0], R[2][0], 0, R[0][1], R[1][1], R[2][1], 0, R[0][2], R[1][2], R[2][2], 0, t[0], t[1], t[2], 1];
}
export function fromPoseQ(p: number[], q: number[]): M4 {  // q = (w, x, y, z), as the pipeline writes it
  const [w, x, y, z] = q, n = Math.hypot(w, x, y, z), a = w / n, b = x / n, c = y / n, d = z / n;
  return fromRT([[1 - 2 * (c * c + d * d), 2 * (b * c - d * a), 2 * (b * d + c * a)],
                 [2 * (b * c + d * a), 1 - 2 * (b * b + d * d), 2 * (c * d - b * a)],
                 [2 * (b * d - c * a), 2 * (c * d + b * a), 1 - 2 * (b * b + c * c)]], p);
}
export const apply = (m: M4, p: number[]) => [0, 1, 2].map(r => m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r]);

function solve(A: number[][], b: number[]): number[] | null {  // Gaussian elimination with partial pivoting
  const n = b.length, M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    if (Math.abs(M[p][c]) < 1e-12) return null; [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < n; r++) if (r !== c) { const f = M[r][c] / M[c][c]; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  return M.map((row, i) => row[n] / row[i]);
}

/** Four point correspondences on a plane. Normalised image coordinates keep the solve well-conditioned. */
export function fitHomography(src: Px[], dst: Px[]): number[][] | null {
  const A: number[][] = [], b: number[] = [];
  for (let i = 0; i < 4; i++) {
    const { x: X, y: Y } = src[i], { x, y } = dst[i];
    A.push([X, Y, 1, 0, 0, 0, -x * X, -x * Y]); b.push(x);
    A.push([0, 0, 0, X, Y, 1, -y * X, -y * Y]); b.push(y);
  }
  const s = solve(A, b); if (!s) return null;
  return [[s[0], s[1], s[2]], [s[3], s[4], s[5]], [s[6], s[7], 1]];
}

/** Marker plane (metres) to pixels, ordered top-left, top-right, bottom-right, bottom-left. */
export function homography(px: Px[], size: number): number[][] | null {
  const h = size / 2;
  return fitHomography([{ x: -h, y: h }, { x: h, y: h }, { x: h, y: -h }, { x: -h, y: -h }], px);
}

const norm = (v: number[]) => { const n = Math.hypot(...v); return v.map(x => x / n); };
const cross = (a: number[], b: number[]) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** camera_from_marker (OpenGL camera frame) from the 4 corner pixels (image y down), or null. */
export function markerInCamera(px: Px[], k: K, size: number): M4 | null {
  const H = homography(px, size); if (!H) return null;
  // K^-1 H: columns h1, h2, h3 in the OpenCV camera frame (x right, y down, z forward)
  const ki = (v: number[]) => [(v[0] - k.cx * v[2]) / k.fx, (v[1] - k.cy * v[2]) / k.fy, v[2]];
  const col = (j: number) => ki([H[0][j], H[1][j], H[2][j]]);
  let h1 = col(0), h2 = col(1), h3 = col(2);
  const lam = 2 / (Math.hypot(...h1) + Math.hypot(...h2));
  h1 = h1.map(v => v * lam); h2 = h2.map(v => v * lam); h3 = h3.map(v => v * lam);
  if (h3[2] < 0) { h1 = h1.map(v => -v); h2 = h2.map(v => -v); h3 = h3.map(v => -v); }  // the marker is in front
  const r1 = norm(h1), r2 = norm(h2.map((v, i) => v - dot(r1, h2) * r1[i])), r3 = cross(r1, r2);
  // OpenCV camera -> OpenGL camera: flip y and z
  const R = [[r1[0], r2[0], r3[0]], [-r1[1], -r2[1], -r3[1]], [-r1[2], -r2[2], -r3[2]]];
  return fromRT(R, [h3[0], -h3[1], -h3[2]]);
}

/** One sighting -> xr_from_twin, kept upright: gravity is known on both sides, so only the turn about +y and the
    offset are taken from the marker (a tilted read of a small square would otherwise tip the whole twin).
    Returned as [yaw radians, tx, ty, tz]. */
export function sighting(xrFromCamera: M4, cameraFromMarker: M4, twinFromMarker: M4): number[] {
  const xrM = mul(xrFromCamera, cameraFromMarker);
  // yaw: the marker's x axis in each frame, flattened onto the floor
  const ax = (m: M4) => Math.atan2(-m[2], m[0]);
  let yaw = ax(xrM) - ax(twinFromMarker);
  while (yaw > Math.PI) yaw -= 2 * Math.PI; while (yaw < -Math.PI) yaw += 2 * Math.PI;
  const c = Math.cos(yaw), s = Math.sin(yaw), pt = [twinFromMarker[12], twinFromMarker[13], twinFromMarker[14]];
  const rot = [c * pt[0] + s * pt[2], pt[1], -s * pt[0] + c * pt[2]];
  return [yaw, xrM[12] - rot[0], xrM[13] - rot[1], xrM[14] - rot[2]];
}

export function yawMatrix(s: number[]): M4 {  // [yaw, tx, ty, tz] -> xr_from_twin
  const c = Math.cos(s[0]), n = Math.sin(s[0]);
  return [c, 0, -n, 0, 0, 1, 0, 0, n, 0, c, 0, s[1], s[2], s[3], 1];
}

/** Median of sightings (yaw by circular median about the first), and how much they disagree. */
export function combine(ss: number[][]): { s: number[]; spreadM: number; spreadDeg: number } | null {
  if (!ss.length) return null;
  const med = (a: number[]) => { const b = [...a].sort((x, y) => x - y), m = b.length >> 1; return b.length % 2 ? b[m] : (b[m - 1] + b[m]) / 2; };
  const y0 = ss[0][0], yaws = ss.map(s => { let d = s[0] - y0; while (d > Math.PI) d -= 2 * Math.PI; while (d < -Math.PI) d += 2 * Math.PI; return y0 + d; });
  const s = [med(yaws), med(ss.map(v => v[1])), med(ss.map(v => v[2])), med(ss.map(v => v[3]))];
  const spreadM = med(ss.map(v => Math.hypot(v[1] - s[1], v[2] - s[2], v[3] - s[3])));
  const spreadDeg = med(yaws.map(y => Math.abs(y - s[0]))) * 180 / Math.PI;
  return { s, spreadM, spreadDeg };
}

/** AR navigation's floor-plan fit (walk/ar.ts) from xr_from_twin: (x, z) both ways, no scale. */
export function fitFromMatrix(m: M4) {
  type V2 = [number, number];
  const toAr = (q: V2): V2 => [m[0] * q[0] + m[8] * q[1] + m[12], m[2] * q[0] + m[10] * q[1] + m[14]];
  const toTwin = (p: V2): V2 => { const dx = p[0] - m[12], dz = p[1] - m[14]; return [m[0] * dx + m[2] * dz, m[8] * dx + m[10] * dz]; };
  return { scale: 1, toTwin, toAr };
}
