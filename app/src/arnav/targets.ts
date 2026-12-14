// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
/* What to aim at while lining up: things a person can find in the real room and in the twin alike.
   - Room corners: the walkable floor's largest connected area, its convex hull, and the smallest rectangle around
     that hull (rotating the hull 0..90 degrees). Its four corners sit where the walls meet, a cell or two inside.
   - Places: pinned or AI-found things (the blackboard, a door). For World AR the user aims at the floor right under
     the thing, against the wall; for Compass AR at the thing itself.
   Pure (no DOM): test/arnav.test.mts runs it. */
import { spread, type V2 } from './align.ts';

export interface GridLike { data: Uint8Array; meta: { origin: [number, number]; cell: number; width: number; height: number } }
export interface PlaceLike { id: string; name: string; p: [number, number, number]; pinned?: boolean; ai?: { conf: number } }
export interface Target { id: string; x: number; z: number; kind: 'corner' | 'place'; name: string; hint: string }

/** Free cells of the largest 4-connected free area, as cell indices. */
export function mainArea(g: GridLike): number[] {
  const { width: w, height: h } = g.meta, seen = new Uint8Array(w * h); let best: number[] = [];
  for (let s = 0; s < w * h; s++) {
    if (g.data[s] || seen[s]) continue;
    const comp: number[] = [], st = [s]; seen[s] = 1;
    while (st.length) {
      const k = st.pop()!; comp.push(k); const i = k % w, j = (k - i) / w;
      for (const [di, dj] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { const a = i + di, b = j + dj; if (a < 0 || b < 0 || a >= w || b >= h) continue; const n = b * w + a; if (!g.data[n] && !seen[n]) { seen[n] = 1; st.push(n); } }
    }
    if (comp.length > best.length) best = comp;
  }
  return best;
}

function hull(pts: V2[]): V2[] {
  const p = [...pts].sort((a, b) => a[0] - b[0] || a[1] - b[1]); if (p.length < 3) return p;
  const cr = (o: V2, a: V2, b: V2) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo: V2[] = [], up: V2[] = [];
  for (const q of p) { while (lo.length >= 2 && cr(lo[lo.length - 2], lo[lo.length - 1], q) <= 0) lo.pop(); lo.push(q); }
  for (const q of p.reverse()) { while (up.length >= 2 && cr(up[up.length - 2], up[up.length - 1], q) <= 0) up.pop(); up.push(q); }
  return lo.slice(0, -1).concat(up.slice(0, -1));
}

/** The four corners of the smallest rectangle around the main walkable area, or [] if there is no floor. */
export function roomCorners(g: GridLike): V2[] {
  const area = mainArea(g); if (area.length < 20) return [];
  const { width: w, cell, origin } = g.meta, pts: V2[] = [];
  for (const k of area) { const i = k % w, j = (k - i) / w, x = origin[0] + i * cell, z = origin[1] + j * cell; pts.push([x, z], [x + cell, z], [x, z + cell], [x + cell, z + cell]); }
  const H = hull(pts); let best: { a: number; area: number; box: number[] } | null = null;
  for (let d = 0; d < 90; d += .5) {
    const a = d * Math.PI / 180, c = Math.cos(a), s = Math.sin(a); let x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity;
    for (const [x, z] of H) { const u = c * x + s * z, v = -s * x + c * z; x0 = Math.min(x0, u); x1 = Math.max(x1, u); z0 = Math.min(z0, v); z1 = Math.max(z1, v); }
    const ar = (x1 - x0) * (z1 - z0); if (!best || ar < best.area) best = { a, area: ar, box: [x0, x1, z0, z1] };
  }
  const { a, box: [x0, x1, z0, z1] } = best!, c = Math.cos(a), s = Math.sin(a);
  return ([[x0, z0], [x1, z0], [x1, z1], [x0, z1]] as V2[]).map(([u, v]) => [c * u - s * v, s * u + c * v] as V2);
}

const nearestName = (x: number, z: number, places: PlaceLike[]) => {
  let best: PlaceLike | null = null, bd = Infinity;
  for (const p of places) { const d = Math.hypot(p.p[0] - x, p.p[2] - z); if (d < bd) { bd = d; best = p; } }
  return best && bd < 4 ? best.name : null;
};

/** Candidates for line-up, best first: room corners, then pinned places, then confident AI places.
    `floor`: World AR wants floor points; Compass AR wants things to point at. */
export function lineUpTargets(g: GridLike | null, places: PlaceLike[], floor: boolean): Target[] {
  const out: Target[] = [];
  if (g) roomCorners(g).forEach(([x, z], i) => {
    const near = nearestName(x, z, places);
    out.push({ id: `corner-${i}`, x, z, kind: 'corner', name: near ? `Corner near ${near}` : `Room corner ${i + 1}`,
      hint: floor ? 'Aim the ring at the floor exactly where the two walls meet.' : 'Point the cross at that corner of the room, where the two walls meet.' });
  });
  const good = places.filter(p => p.pinned || (p.ai?.conf ?? 0) >= .8);
  for (const p of good) out.push({ id: `place-${p.id}`, x: p.p[0], z: p.p[2], kind: 'place', name: p.name,
    hint: floor ? `Aim the ring at the floor right under the middle of the ${p.name.toLowerCase()}, against the wall.` : `Point the cross at the middle of the ${p.name.toLowerCase()}.` });
  // drop near-duplicates (four blackboards on one wall are one target)
  const keep: Target[] = [];
  for (const t of out) if (!keep.some(k => Math.hypot(k.x - t.x, k.z - t.z) < 1.2)) keep.push(t);
  return keep;
}

/** The targets to ask for, in order: `k` of them spread around the room, the rest kept as spares. */
export function planLineUp(cands: Target[], k: number): { ask: Target[]; spare: Target[] } {
  const corners = cands.filter(c => c.kind === 'corner');
  const pool = corners.length >= k ? corners.concat(cands.filter(c => c.kind !== 'corner')) : cands;
  const ask = spread(pool.slice(0, Math.max(k, corners.length)), k);
  return { ask, spare: cands.filter(c => !ask.includes(c)) };
}
