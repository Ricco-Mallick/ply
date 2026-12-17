// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
/* Places in a twin, and routes between them on the occupancy grid.
   The lab ships hand-placed places for two scenes (found by hit-testing the splat from probe views, see
   app/scripts/probe-pick.mjs): the bundled demo bedroom and the first real capture (job 0ffc07fb).
   In the product they come from people pinning spots and from the AI labelling pass. */
import type { OccupancyGrid } from '../walk/scene';

export type Category = 'Furniture' | 'Storage' | 'Exits' | 'Things';
export interface Place {
  id: string; name: string; cat: Category; p: [number, number, number];
  /** AI detection: class, confidence, half-size of the box around it, and the box's turn about +y in radians (labels v2
      writes it only for furniture standing askew; boxes along the scene's axes have none) */
  ai?: { cls: string; conf: number; half: [number, number, number]; yaw?: number };
  pinned?: boolean;
  /** a seat: where the chair itself is (p is the standing spot in front of it, where routes end) */
  seat?: [number, number, number];
  /** the place's info card: a note, an http(s) link, a small photo of the spot (JPEG data URL) */
  info?: PlaceInfo;
}
export interface PlaceInfo { note?: string; link?: string; photo?: string }

/** The first real capture (job 0ffc07fb): floor at y = 0. */
export const ROOM_PLACES: Place[] = [
  { id: 'desk', name: 'Study desk', cat: 'Furniture', p: [0.62, 0.86, 1.62], pinned: true, ai: { cls: 'desk', conf: .93, half: [.55, .42, .32] } },
  { id: 'laptop', name: 'Laptop', cat: 'Things', p: [0.56, 1.07, 1.83], ai: { cls: 'laptop', conf: .97, half: [.2, .14, .16] } },
  { id: 'flowers', name: 'Flower shelf', cat: 'Storage', p: [1.46, 1.72, 1.52], pinned: true, ai: { cls: 'potted plant', conf: .88, half: [.26, .24, .2] } },
  { id: 'door', name: 'Main door', cat: 'Exits', p: [-0.98, 1.2, 2.19], pinned: true, ai: { cls: 'door', conf: .91, half: [.45, 1.0, .08] } },
  { id: 'helmets', name: 'Helmet hooks', cat: 'Storage', p: [-3.11, 1.43, 1.56], pinned: true, ai: { cls: 'helmet', conf: .84, half: [.12, .32, .5] } },
  { id: 'clothes', name: 'Clothes rack', cat: 'Storage', p: [-1.2, 1.15, -1.75], pinned: true, ai: { cls: 'clothing', conf: .79, half: [.55, .45, .18] } },
  { id: 'shelf', name: 'Wall shelf', cat: 'Storage', p: [-0.33, 1.75, -2.1], ai: { cls: 'shelf', conf: .72, half: [.3, .2, .14] } },
  { id: 'curtain', name: 'Curtained doorway', cat: 'Exits', p: [2.2, 1.44, -1.1], pinned: true, ai: { cls: 'door', conf: .67, half: [.1, .9, .5] } },
  { id: 'chair', name: 'Chair', cat: 'Furniture', p: [1.4, 0.55, 0.06], ai: { cls: 'chair', conf: .95, half: [.3, .45, .3] } },
];

/** The bundled demo bedroom (Aholo capture): floor at y = -1.13. */
export const DEMO_PLACES: Place[] = [
  { id: 'doorway', name: 'Hall doorway', cat: 'Exits', p: [-1.28, 0.21, -3.09], pinned: true, ai: { cls: 'door', conf: .94, half: [.45, 1.05, .1] } },
  { id: 'sidedoor', name: 'Side door', cat: 'Exits', p: [2.4, 0.39, 0.46], pinned: true, ai: { cls: 'door', conf: .9, half: [.1, 1.05, .45] } },
  { id: 'window', name: 'Window', cat: 'Things', p: [0.43, 0.57, 2.39], pinned: true, ai: { cls: 'window', conf: .96, half: [.55, .75, .1] } },
  { id: 'wardrobe', name: 'Wardrobe', cat: 'Storage', p: [-2.35, 0.55, -2.33], pinned: true, ai: { cls: 'wardrobe', conf: .92, half: [.5, 1.0, .3] } },
  { id: 'fireplace', name: 'Fireplace', cat: 'Things', p: [2.05, -.16, -1.06], pinned: true, ai: { cls: 'fireplace', conf: .81, half: [.18, .5, .75] } },
  { id: 'desk', name: 'Writing desk', cat: 'Furniture', p: [1.84, -.32, 1.66], pinned: true, ai: { cls: 'desk', conf: .88, half: [.5, .4, .3] } },
  { id: 'bed', name: 'Double bed', cat: 'Furniture', p: [.31, -.72, -2.11], pinned: true, ai: { cls: 'bed', conf: .97, half: [.55, .3, 1.0] } },
  { id: 'twinbed', name: 'Twin beds', cat: 'Furniture', p: [-1.27, -.41, 1.49], pinned: true, ai: { cls: 'bed', conf: .95, half: [1.0, .35, .5] } },
  { id: 'armchair', name: 'Armchair', cat: 'Furniture', p: [-1.66, -.71, -2.27], ai: { cls: 'chair', conf: .93, half: [.35, .45, .35] } },
  { id: 'lamp', name: 'Floor lamp', cat: 'Things', p: [-2.73, .22, .54], ai: { cls: 'lamp', conf: .86, half: [.2, .85, .2] } },
  { id: 'nightstand', name: 'Nightstand', cat: 'Storage', p: [1.53, -.42, -2.49], ai: { cls: 'nightstand', conf: .79, half: [.22, .35, .22] } },
  { id: 'radiator', name: 'Radiator', cat: 'Things', p: [.36, -.6, 2.12], ai: { cls: 'radiator', conf: .74, half: [.4, .3, .08] } },
  { id: 'ship', name: 'Model ship', cat: 'Things', p: [2.22, .19, -.86], ai: { cls: 'boat', conf: .69, half: [.12, .25, .3] } },
];

/** Place set and opening view for a scene URL (no scene = the bundled demo). */
export function placesFor(scene: string | null) {
  if (scene?.includes('0ffc07fb')) return { places: ROOM_PLACES, start: { x: -.38, z: -.02, yaw: Math.PI * 1.1, pitch: -.12 } };
  return { places: DEMO_PLACES, start: { x: .8, z: -.15, yaw: .35, pitch: -.12 } };
}

/** Distance (in cells) from every cell to the nearest blocked one, or to the outside of the grid, which the walker treats
    as blocked too (walk/scene.ts): two-pass chamfer transform. */
export function clearance(g: OccupancyGrid) {
  const { width: w, height: h } = g.meta, d = new Float32Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const i = y * w + x; d[i] = g.data[i] ? 0 : Math.min(x + 1, y + 1, w - x, h - y); }
  const pass = (y0: number, y1: number, dy: number, x0: number, x1: number, dx: number) => {
    for (let y = y0; y !== y1; y += dy) for (let x = x0; x !== x1; x += dx) {
      const i = y * w + x; if (!d[i]) continue;
      for (const [ox, oy, c] of [[-dx, 0, 1], [0, -dy, 1], [-dx, -dy, 1.414], [dx, -dy, 1.414]]) {
        const X = x + ox, Y = y + oy; if (X >= 0 && Y >= 0 && X < w && Y < h) d[i] = Math.min(d[i], d[Y * w + X] + c);
      }
    }
  };
  pass(0, h, 1, 0, w, 1); pass(h - 1, -1, -1, w - 1, -1, -1);
  return d;
}

/* How far from the walls a route keeps, in cells of clearance() for metres beyond the walker's radius (need()).
   clearance() counts cells between cell centres with 1 / 1.414 steps, which reads up to 8.3% long, and a point of a
   route can lie anywhere in its cell, up to half a diagonal nearer a wall than the centre. So a route that keeps `m`
   metres clear needs (m / cell + √½) × 1.09 cells: that is PREFER, 23 cm beyond the walker where there is room. LEAST
   checks cell centres only: a squeeze the walker fits through, where a route may graze a wall by up to 2 cm rather than
   be refused (test/walk.test.mts: a 0.5 m door gets a route, a 0.4 m one none).

   Routes used to be tried at five clearances widest first, taking the first that found any route at all: an aisle
   narrower than about 1.05 m failed the widest, so a long way round through a wide corridor won over the short aisle,
   up to 4.9 times as long on the classroom twin (job 6efa). Now there is one search, at LEAST, where a step costs its
   length times 1 + (DETOUR - 1) × how far inside PREFER its cell is (0 at PREFER or beyond, 1 at LEAST). The route
   keeps to the middle of an aisle and away from walls wherever that costs little, and is never more than DETOUR times
   as long as the shortest the walker fits along: no route costs more than DETOUR × its length, and the shortest costs
   at most that. */
const PREFER: [number, number, number] = [.23, Math.SQRT1_2, 1.09], LEAST: [number, number, number] = [0, .5, 1];
/** LEAST for twins with numbered seats (Navigator's `squeeze`): the legroom between auditorium rows is narrower than the
    walker on a 10 cm grid, so a route to a seat may run up to 4 cm inside the walker's radius, rather than every seat
    being a pocket that routes to the same aisle. */
const SQUEEZE: [number, number, number] = [-.04, 0, 1];
/** The most a route is lengthened to keep clear of walls, as a factor of the shortest route the walker fits along. */
export const DETOUR = 1.2;
/** A destination whose floor spot lies in a pocket smaller than this (m², where the walker fits: the floor between two
    rows of benches, closed in by them) is reached at the nearest spot the visitor can get to, up to REACH_M from it. A
    larger area the visitor cannot get to is somewhere else (the next room behind a door too narrow to pass): no route. */
const POCKET_M2 = 3, REACH_M = 3;

export class Navigator {
  clr: Float32Array; w: number; h: number; cell: number; ox: number; oz: number; grid: OccupancyGrid; radius: number;
  /** connected areas where the walker fits (clearance >= the LEAST need), 0 where it does not; and each area's cells */
  comp: Int32Array; compCells: number[];
  /** `radius`: the walker's (walk/walker.ts RADIUS), which every route keeps clear of the walls. */
  least: [number, number, number];
  constructor(grid: OccupancyGrid, radius: number, squeeze = false) {
    this.grid = grid; this.radius = radius; this.least = squeeze ? SQUEEZE : LEAST;
    this.clr = clearance(grid); const m = grid.meta; this.w = m.width; this.h = m.height; this.cell = m.cell; this.ox = m.origin[0]; this.oz = m.origin[1];
    [this.comp, this.compCells] = this.areas(this.need(...this.least));
  }
  idx(x: number, z: number) { return [Math.floor((x - this.ox) / this.cell), Math.floor((z - this.oz) / this.cell)] as const; }
  pos(i: number, j: number): [number, number] { return [this.ox + (i + .5) * this.cell, this.oz + (j + .5) * this.cell]; }
  ok(i: number, j: number, need: number) { return i >= 0 && j >= 0 && i < this.w && j < this.h && this.clr[j * this.w + i] >= need; }
  /** Cells of clearance for a route that keeps `extra` metres beyond the walker's radius, with `slack` cells for where in
      a cell it runs and `chamfer` for how long clearance() reads. */
  need(extra: number, slack: number, chamfer: number) { return ((this.radius + extra) / this.cell + slack) * chamfer; }

  /** Nearest cell with at least `need` cells of clearance (a place on a wall becomes the floor spot in front of it). */
  nearestFree(x: number, z: number, need: number): [number, number] | null {
    const [ci, cj] = this.idx(x, z);
    for (let r = 0; r < 40; r++) {
      let best: [number, number] | null = null, bd = Infinity;
      for (let j = cj - r; j <= cj + r; j++) for (let i = ci - r; i <= ci + r; i++) {
        if (Math.max(Math.abs(i - ci), Math.abs(j - cj)) !== r || !this.ok(i, j, need)) continue;
        const d = (i - ci) ** 2 + (j - cj) ** 2; if (d < bd) { bd = d; best = [i, j]; }
      }
      if (best) return best;
    }
    return null;
  }
  /** 4-connected areas of cells with `need` clearance (a diagonal step without corner cutting joins nothing more). */
  private areas(need: number): [Int32Array, number[]] {
    const { w, h } = this, lab = new Int32Array(w * h), size = [0], stack: number[] = [];
    for (let s = 0; s < w * h; s++) {
      if (lab[s] || this.clr[s] < need) continue;
      const id = size.length; size.push(0); lab[s] = id; stack.push(s);
      while (stack.length) {
        const k = stack.pop()!, i = k % w, j = (k - i) / w; size[id]++;
        for (const [di, dj] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          const ni = i + di, nj = j + dj, q = nj * w + ni;
          if (ni >= 0 && nj >= 0 && ni < w && nj < h && !lab[q] && this.clr[q] >= need) { lab[q] = id; stack.push(q); }
        }
      }
    }
    return [lab, size];
  }
  /** The cell of area `id` nearest (x, z), within `reach` metres; of cells as near as that to a cell, the one nearest
      `near` (a place in the middle of a block of benches is as near from either side: the visitor's side wins). */
  private nearestIn(x: number, z: number, id: number, reach: number, near: [number, number]): [number, number] | null {
    const [ci, cj] = this.idx(x, z), R = Math.ceil(reach / this.cell), [ni, nj] = this.idx(near[0], near[1]);
    let best: [number, number] | null = null, bd = Infinity, bn = Infinity, stop = R;
    for (let r = 0; r <= stop; r++) {
      for (let j = Math.max(0, cj - r); j <= Math.min(this.h - 1, cj + r); j++) for (let i = Math.max(0, ci - r); i <= Math.min(this.w - 1, ci + r); i++) {
        if (Math.max(Math.abs(i - ci), Math.abs(j - cj)) !== r || this.comp[j * this.w + i] !== id) continue;
        const d = Math.hypot(i - ci, j - cj), dn = Math.hypot(i - ni, j - nj);
        if (d > R) continue;
        if (d < bd - 1) { bd = d; bn = dn; best = [i, j]; stop = Math.min(R, Math.ceil(d) + 2); }
        else if (d <= bd + 1 && dn < bn) { bd = Math.min(bd, d); bn = dn; best = [i, j]; }
      }
    }
    return best;
  }

  /** The shortest route the walker fits along, kept clear of walls where that costs at most DETOUR (see PREFER), then
      string-pulled to straight runs. From the floor spot nearest `from` to the one nearest `to` that can be reached from
      it. Returns floor points (x, z) or null. */
  route(from: [number, number], to: [number, number]): [number, number][] | null {
    const least = this.need(...this.least), prefer = this.need(...PREFER);
    const a = this.nearestFree(from[0], from[1], least); if (!a) return null;
    const id = this.comp[a[1] * this.w + a[0]];
    let b = this.nearestFree(to[0], to[1], least);
    if (!b || this.comp[b[1] * this.w + b[0]] !== id) {
      // a floor spot in a pocket nobody walks into, or none near: the nearest spot that can be reached. A large area
      // that cannot be reached is a place the visitor cannot get to from here.
      if (b && this.compCells[this.comp[b[1] * this.w + b[0]]] * this.cell * this.cell >= POCKET_M2) return null;
      b = this.nearestIn(to[0], to[1], id, REACH_M, from); if (!b) return null;
    }
    const cells = this.astar(a, b, least, prefer); if (!cells) return null;
    return this.pull(cells, least, prefer);
  }
  private astar(a: readonly [number, number], b: readonly [number, number], least: number, prefer: number) {
    const { w } = this, N = w * this.h, g = new Float32Array(N).fill(Infinity), came = new Int32Array(N).fill(-1), closed = new Uint8Array(N);
    const start = a[1] * w + a[0], goal = b[1] * w + b[0]; g[start] = 0;
    const hh = (k: number) => Math.hypot(k % w - b[0], Math.floor(k / w) - b[1]);
    const span = Math.max(1e-6, prefer - least), cost = (k: number) => 1 + (DETOUR - 1) * Math.min(1, Math.max(0, (prefer - this.clr[k]) / span));
    const heap = new Heap(); heap.push(start, hh(start));
    while (heap.size) {
      const cur = heap.pop();
      if (cur === goal) { const out: [number, number][] = []; for (let k = cur; k !== -1; k = came[k]) out.push([k % w, Math.floor(k / w)]); return out.reverse(); }
      if (closed[cur]) continue; closed[cur] = 1;
      const ci = cur % w, cj = Math.floor(cur / w);
      for (let dj = -1; dj <= 1; dj++) for (let di = -1; di <= 1; di++) {
        if (!di && !dj) continue; const ni = ci + di, nj = cj + dj; if (!this.ok(ni, nj, least)) continue;
        if (di && dj && (!this.ok(ci + di, cj, least) || !this.ok(ci, cj + dj, least))) continue; // no corner cutting
        const k = nj * w + ni, ng = g[cur] + (di && dj ? Math.SQRT2 : 1) * (cost(cur) + cost(k)) / 2;
        if (ng < g[k]) { g[k] = ng; came[k] = cur; heap.push(k, ng + hh(k)); }
      }
    }
    return null;
  }
  /** Line of sight on the grid at the given clearance (the same as the cells of the route: a straight run must not
      cut closer to a wall than they do). */
  see(a: [number, number], b: [number, number], need: number) {
    const L = Math.hypot(b[0] - a[0], b[1] - a[1]), n = Math.ceil(L / (this.cell * .5));
    for (let k = 0; k <= n; k++) { const t = k / Math.max(1, n), [i, j] = this.idx(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t); if (!this.ok(i, j, need)) return false; }
    return true;
  }
  /** Straight runs over the route's cells: a run may skip cells when it keeps as clear of the walls as the cells it
      skips do (up to PREFER), so it never cuts closer to a wall than the route itself went there. */
  private pull(cells: [number, number][], least: number, prefer: number) {
    const pts = cells.map(([i, j]) => this.pos(i, j));
    if (pts.length < 3) return pts;
    const c = cells.map(([i, j]) => Math.max(least, Math.min(prefer, this.clr[j * this.w + i])));
    const out = [pts[0]]; let k = 0;
    while (k < pts.length - 1) {
      let lo = c[k]; const lows: number[] = [];
      for (let j = k + 1; j < pts.length; j++) { lo = Math.min(lo, c[j]); lows.push(lo); }
      let j = pts.length - 1; while (j > k + 1 && !this.see(pts[k], pts[j], lows[j - k - 1])) j--;
      out.push(pts[j]); k = j;
    }
    return out;
  }
}

/** Binary min-heap of cell indices by priority, for the A* open set. */
class Heap {
  private k: number[] = []; private p: number[] = [];
  get size() { return this.k.length; }
  push(key: number, pri: number) {
    const { k, p } = this; let i = k.length; k.push(key); p.push(pri);
    while (i > 0) { const up = (i - 1) >> 1; if (p[up] <= pri) break; k[i] = k[up]; p[i] = p[up]; i = up; }
    k[i] = key; p[i] = pri;
  }
  pop() {
    const { k, p } = this, top = k[0], key = k.pop()!, pri = p.pop()!, n = k.length;
    if (n) {
      let i = 0;
      for (;;) { let c = 2 * i + 1; if (c >= n) break; if (c + 1 < n && p[c + 1] < p[c]) c++; if (p[c] >= pri) break; k[i] = k[c]; p[i] = p[c]; i = c; }
      k[i] = key; p[i] = pri;
    }
    return top;
  }
}

export const pathLength = (p: [number, number][]) => p.slice(1).reduce((s, q, i) => s + Math.hypot(q[0] - p[i][0], q[1] - p[i][1]), 0);

/** Turn-by-turn from a pulled path: one step per corner. Angles use the viewer's yaw convention (forward = -z). */
export function steps(p: [number, number][], dest: string) {
  const out: { text: string; at: number }[] = []; let run = 0;
  for (let i = 1; i < p.length; i++) {
    const seg = Math.hypot(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]); run += seg;
    if (i === p.length - 1) { out.push({ text: `Arrive at ${dest}`, at: run }); break; }
    const a1 = Math.atan2(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]), a2 = Math.atan2(p[i + 1][0] - p[i][0], p[i + 1][1] - p[i][1]);
    let d = a2 - a1; while (d > Math.PI) d -= 2 * Math.PI; while (d < -Math.PI) d += 2 * Math.PI;
    const deg = d * 180 / Math.PI; if (Math.abs(deg) < 20) continue;
    out.push({ text: `${Math.abs(deg) > 120 ? 'Turn around' : Math.abs(deg) > 55 ? (deg > 0 ? 'Turn left' : 'Turn right') : (deg > 0 ? 'Bear left' : 'Bear right')} in ${run.toFixed(1)} m`, at: run });
  }
  return out;
}
