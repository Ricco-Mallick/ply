// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
/* Routes on real twins: the classroom block (job 6efa, 1,447 frames, 2 classrooms and a corridor) on the grid the app
   shows (from the camera solve, 10 cm cells) and on the depth grid of the same capture (job c70bc338, 5 cm cells).
   The fixtures are those grids as the viewer reads them and the position of every frame (scripts/route_fixture.py).

   The person walked between any two frames, so the walk is the yardstick: a route between the spots where two frames
   were taken must exist and be no longer than DETOUR (1.2) times the shortest way along the walk (the frames joined in
   capture order and wherever two passes come within 0.3 m). With routes tried widest clearance first, 13 of these 300
   pairs on each grid went over 1.2 times, the worst 4.9 times (1.1 m apart, routed 5.5 m round), and routes started
   up to 3 m from the visitor (2026-12-13, docs/EXPERIMENTS.md).
   The "-rebuilt" fixtures are the same twins' grids as feat/occupancy-v2 builds them (the walked corridor 0.3 m either
   side, the grid over every frame; c70's simulated on its published depth grid): no frame is stranded on them.
   Run: node --experimental-strip-types test/routes-real.test.mts */
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { GridCollider, type Grid } from '../src/walk/collider.ts';
import { RADIUS as R, SPEED, walkFrame, type Walker } from '../src/walk/walker.ts';
import { Navigator, DETOUR, pathLength } from '../src/lab/places.ts';

let fail = 0; const check = (name: string, ok: boolean) => { console.log(ok ? 'ok  ' : 'FAIL', name); if (!ok) fail++; };
type P = [number, number];
const d2 = (a: P, b: P) => Math.hypot(a[0] - b[0], a[1] - b[1]);

for (const stem of ['classroom-6efa', 'classroom-c70-depth', 'classroom-6efa-rebuilt', 'classroom-c70-depth-rebuilt']) {
  const F = JSON.parse(readFileSync(new URL(`./fixtures/${stem}.json`, import.meta.url), 'utf8'));
  const raw = gunzipSync(readFileSync(new URL(`./fixtures/${stem}.bin.gz`, import.meta.url)));
  const tag = `(${stem}, ${F.cell * 100} cm cells)`;
  check(`the fixture is the grid it was written from (${stem.endsWith('-rebuilt') ? 'rebuilt' : 'as the twin published it'}): ${raw.length} bytes, SHA-256 ${F.sha256.slice(0, 12)} ${tag}`,
    raw.length === F.width * F.height && createHash('sha256').update(raw).digest('hex') === F.sha256);
  const data = new Uint8Array(raw.length); for (let i = 0; i < raw.length; i++) data[i] = raw[i] < 128 ? 1 : 0;
  const G: Grid = { data, meta: { origin: F.origin, cell: F.cell, width: F.width, height: F.height } }, O = F.origin;
  /** distance from (x, z) to the nearest blocked cell or the outside of the grid */
  const gap = (x: number, z: number) => {
    const c = F.cell, w = F.width, h = F.height, lx = x - O[0], lz = z - O[1], ci = Math.floor(lx / c), cj = Math.floor(lz / c), n = Math.ceil(R / c) + 2;
    let d = Math.min(lx, w * c - lx, lz, h * c - lz);
    for (let j = Math.max(0, cj - n); j <= Math.min(h - 1, cj + n); j++) for (let i = Math.max(0, ci - n); i <= Math.min(w - 1, ci + n); i++)
      if (data[j * w + i]) d = Math.min(d, Math.hypot(Math.max(O[0] + i * c - x, 0, x - (O[0] + i * c + c)), Math.max(O[1] + j * c - z, 0, z - (O[1] + j * c + c))));
    return d;
  };
  const nav = new Navigator(G as never, R), least = nav.need(0, .5, 1);

  // the walk as a graph: frames in capture order (cut where one step is a jump to elsewhere, as plypipe's path_segments
  // cuts it) and any two frames within 0.3 m
  const fr: P[] = F.frames, n = fr.length, adj: [number, number][][] = fr.map(() => []);
  const steps = fr.slice(1).map((p, i) => d2(p, fr[i])), med = [...steps].sort((a, b) => a - b)[steps.length >> 1];
  steps.forEach((s, i) => { if (s <= Math.max(.75, 8 * med)) { adj[i].push([i + 1, s]); adj[i + 1].push([i, s]); } });
  const bucket = new Map<string, number[]>(), key = (x: number, z: number) => `${Math.floor(x / .3)},${Math.floor(z / .3)}`;
  fr.forEach((p, i) => { const k = key(p[0], p[1]); (bucket.get(k) ?? bucket.set(k, []).get(k)!).push(i); });
  fr.forEach((p, i) => { const bx = Math.floor(p[0] / .3), bz = Math.floor(p[1] / .3);
    for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (const j of bucket.get(`${bx + a},${bz + b}`) ?? []) if (j > i && d2(p, fr[j]) <= .3) { adj[i].push([j, d2(p, fr[j])]); adj[j].push([i, d2(p, fr[j])]); } });
  const walked = (s: number) => {  // Dijkstra over the walk from frame s
    const dist = new Float64Array(n).fill(Infinity), done = new Uint8Array(n); dist[s] = 0;
    for (;;) { let u = -1; for (let i = 0; i < n; i++) if (!done[i] && (u < 0 || dist[i] < dist[u])) u = i; if (u < 0 || dist[u] === Infinity) break; done[u] = 1; for (const [v, w] of adj[u]) if (dist[u] + w < dist[v]) dist[v] = dist[u] + w; }
    return dist;
  };

  // frames whose floor spot lies in a pocket of the grid the walker fits in but cannot leave: the grid is wrong there
  // (someone stood there), and no route can start or end there. plypipe.gridreview lists them for a person to clear.
  const area = (p: P) => { const a = nav.nearestFree(p[0], p[1], least); return a ? nav.compCells[nav.comp[a[1] * nav.w + a[0]]] * F.cell ** 2 : 0; };
  const stranded = new Set(fr.map((p, i) => area(p) < 3 ? i : -1).filter(i => i >= 0));
  if (stem.endsWith('-rebuilt')) check(`no frame stranded in a pocket (${stranded.size}) ${tag}`, stranded.size === 0);

  let seed = 11; const rnd = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32;
  const pairs: [number, number][] = []; while (pairs.length < 300) { const i = Math.floor(rnd() * n), j = Math.floor(rnd() * n); if (d2(fr[i], fr[j]) >= 1) pairs.push([i, j]); }
  const bySource = new Map<number, Float64Array>();
  let routed = 0, expected = 0, worst = 0, over = 0, unfit = 0, startOff = 0, slowest = 0; const sample: P[][] = [];
  for (const [i, j] of pairs) {
    const ok = !stranded.has(i) && !stranded.has(j); if (ok) expected++;
    const t0 = performance.now(), path = nav.route(fr[i], fr[j]); slowest = Math.max(slowest, performance.now() - t0);
    if (!path) continue; routed++;
    const geo = (bySource.get(i) ?? bySource.set(i, walked(i)).get(i)!)[j];
    const len = d2(fr[i], path[0]) + pathLength(path) + d2(path[path.length - 1], fr[j]);
    worst = Math.max(worst, len / geo); if (len > DETOUR * geo + .1) over++;
    const [ci, cj] = nav.idx(fr[i][0], fr[i][1]); if (nav.ok(ci, cj, least) && d2(fr[i], path[0]) > F.cell) startOff++;  // where the walker fits
    for (let s = 1; s < path.length; s++) { const k = Math.ceil(d2(path[s - 1], path[s]) / .02); for (let t = 0; t <= k; t++) if (gap(path[s - 1][0] + (path[s][0] - path[s - 1][0]) * t / k, path[s - 1][1] + (path[s][1] - path[s - 1][1]) * t / k) < R - .021) { unfit++; s = path.length; break; } }
    if (sample.length < 12 && len > 4) sample.push(path);
  }
  check(`a route between the spots of every pair of frames, bar the ${stranded.size} frames the grid strands in a pocket (${routed}/${pairs.length}, ${expected} expected) ${tag}`, routed >= expected && expected >= pairs.length - 2 * stranded.size * pairs.length / n - 5);
  check(`no route longer than ${DETOUR} times the walk between the two frames (${over} over, worst ${worst.toFixed(2)} times) ${tag}`, over === 0);
  check(`every route starts where the frame was taken when the walker fits there (${startOff} start more than a cell away) and every point fits the walker within the 2 cm graze (${unfit} do not) ${tag}`, startOff === 0 && unfit === 0);
  check(`routes take ${slowest.toFixed(0)} ms at most ${tag}`, slowest < 250);
  // Walk follows a dozen of them to the end, as "Take me there" does
  const cc = new GridCollider(G); let walkedOk = 0;
  for (const path of sample) {
    const w: Walker = { x: path[0][0], z: path[0][1], vx: 0, vz: 0 }; let k = 0;
    for (let t = 0; t < 60 && k < path.length; t += .016) {
      const tx = path[k][0] - w.x, tz = path[k][1] - w.z, d = Math.hypot(tx, tz);
      if (d < (k < path.length - 1 ? .35 : .15)) { k++; continue; }
      const s = Math.min(SPEED, d / .016) / d; walkFrame(cc, w, tx * s, tz * s, .016, w);
    }
    if (k === path.length) walkedOk++;
  }
  check(`Walk follows ${sample.length} of those routes to their end (${walkedOk}/${sample.length}) ${tag}`, walkedOk === sample.length && sample.length >= 10);
  // the labelled places: a route to each from the spawn's frame, to its floor spot or the nearest one that can be reached
  const inside = F.places.filter((p: P) => p[0] > O[0] && p[1] > O[1] && p[0] < O[0] + F.width * F.cell && p[1] < O[1] + F.height * F.cell);
  const toPlaces = inside.filter((p: P) => nav.route(fr[0], p)).length;
  check(`a route from the first frame to ${toPlaces} of the ${inside.length} labelled places inside the grid ${tag}`, toPlaces >= inside.length * .97);
}
process.exit(fail ? 1 : 0);
