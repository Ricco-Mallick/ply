// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
/* Places a visitor actually asks for. The twin's places are what the detector found, one by one (175 chairs, 13 desks,
   11 doors in the auditorium), so "the stage" or "the exit at the back" is not among them. These are built from them:
   - Stage: where the podiums are (and the desks beside them); its side of the room is the front.
   - Doors: doors within 2 m of each other are one exit, named by where it is ("Doors, back left").
   - Front row, back row and middle seats: from the chairs, front being the stage's side.
   - Projector screen, kept by name.
   Facing the stage from the seats sets left and right. Pure (no DOM): test/arnav.test.mts runs it. */
import type { V2 } from './align.ts';

export interface PlaceIn { id: string; name: string; cat?: string; p: [number, number, number]; pinned?: boolean; ai?: { cls?: string; conf: number } }
export interface Landmark extends PlaceIn { landmark: true }

const cls = (p: PlaceIn) => (p.ai?.cls ?? p.name).toLowerCase();
const is = (p: PlaceIn, ...k: string[]) => k.some(w => cls(p).includes(w));
const mean = (ps: PlaceIn[]): [number, number, number] => { const s = [0, 0, 0]; for (const p of ps) for (let i = 0; i < 3; i++) s[i] += p.p[i]; return [s[0] / ps.length, s[1] / ps.length, s[2] / ps.length]; };

/** Groups of places within `r` metres of each other (on the floor plane), largest first. */
function clusters(ps: PlaceIn[], r: number): PlaceIn[][] {
  const out: PlaceIn[][] = [], seen = new Set<PlaceIn>();
  for (const p of ps) {
    if (seen.has(p)) continue; const g = [p]; seen.add(p);
    for (let i = 0; i < g.length; i++) for (const q of ps) if (!seen.has(q) && Math.hypot(q.p[0] - g[i].p[0], q.p[2] - g[i].p[2]) <= r) { seen.add(q); g.push(q); }
    out.push(g);
  }
  return out.sort((a, b) => b.length - a.length);
}

export function landmarks(places: PlaceIn[], box: { min: V2; max: V2 }): Landmark[] {
  const out: Landmark[] = [], centre: V2 = [(box.min[0] + box.max[0]) / 2, (box.min[1] + box.max[1]) / 2];
  const add = (id: string, name: string, cat: string, p: [number, number, number]) => out.push({ id: `lm-${id}`, name, cat, p, pinned: true, landmark: true });
  // the stage: the podiums (lecterns), with the desks near them
  const pods = places.filter(p => is(p, 'podium', 'lectern', 'stage'));
  let front: V2 | null = null, stageItems: PlaceIn[] = [];
  if (pods.length) {
    const near = places.filter(p => is(p, 'podium', 'lectern', 'stage', 'desk', 'table') && pods.some(q => Math.hypot(p.p[0] - q.p[0], p.p[2] - q.p[2]) < 3.5));
    stageItems = near; const c = mean(near), d = Math.hypot(c[0] - centre[0], c[2] - centre[1]);
    // the podium nearest the stage's middle is where a person walks to
    const at = pods.reduce((a, b) => Math.hypot(a.p[0] - c[0], a.p[2] - c[2]) <= Math.hypot(b.p[0] - c[0], b.p[2] - c[2]) ? a : b);
    add('stage', 'Stage', 'Landmarks', [at.p[0], at.p[1], at.p[2]]);
    if (d > .5) front = [(c[0] - centre[0]) / d, (c[2] - centre[1]) / d];
  }
  // left and right as seen facing the stage: right = front turned clockwise seen from above (+y up)
  const half = [(box.max[0] - box.min[0]) / 2, (box.max[1] - box.min[1]) / 2];
  const where = (x: number, z: number) => {
    if (!front) return '';
    const rx = x - centre[0], rz = z - centre[1], along = rx * front[0] + rz * front[1], side = rx * -front[1] + rz * front[0];
    const L = Math.abs(front[0]) * half[0] + Math.abs(front[1]) * half[1], W = Math.abs(front[1]) * half[0] + Math.abs(front[0]) * half[1];
    const a = along > .25 * L ? 'near the stage' : along < -.25 * L ? 'back' : '', s = side > .3 * W ? 'right' : side < -.3 * W ? 'left' : '';
    return [a, s].filter(Boolean).join(' ') || 'middle';
  };
  // exits: doors close together are one
  const doors = clusters(places.filter(p => is(p, 'door', 'exit')), 2);
  const named = new Map<string, number>();
  for (const g of doors) {
    const c = mean(g), w = where(c[0], c[2]), base = w ? `Doors, ${w}` : 'Doors', k = (named.get(base) ?? 0) + 1; named.set(base, k);
    add(`doors-${out.length}`, k > 1 ? `${base} ${k}` : base, 'Exits', c);
  }
  // seats: the front and back rows and the middle, front being the stage's side
  const al = (p: PlaceIn) => front ? (p.p[0] - centre[0]) * front[0] + (p.p[2] - centre[1]) * front[1] : 0;
  // chairs up on the stage (panel seats) are not audience seats: drop those level with or past the stage's near edge
  const edge = stageItems.length ? Math.min(...stageItems.map(al)) - .3 : Infinity;
  const chairs = places.filter(p => is(p, 'chair', 'seat') && al(p) < edge);
  if (chairs.length >= 6 && front) {
    const sd = (p: PlaceIn) => Math.abs((p.p[0] - centre[0]) * -front![1] + (p.p[2] - centre[1]) * front![0]);
    const byAlong = [...chairs].sort((a, b) => al(a) - al(b)), c = mean(chairs);
    // a row: the chairs within 60 cm of the end one, and of those the one nearest the room's middle line
    const row = (end: PlaceIn) => chairs.filter(p => Math.abs(al(p) - al(end)) < .6).reduce((a, b) => sd(a) <= sd(b) ? a : b);
    add('front-row', 'Front row seats', 'Seats', row(byAlong[byAlong.length - 1]).p);
    add('back-row', 'Back row seats', 'Seats', row(byAlong[0]).p);
    const m = chairs.reduce((a, b) => Math.hypot(a.p[0] - c[0], a.p[2] - c[2]) <= Math.hypot(b.p[0] - c[0], b.p[2] - c[2]) ? a : b);
    add('middle-seats', 'Middle seats', 'Seats', m.p);
  }
  for (const p of places.filter(p => is(p, 'projector screen', 'screen', 'whiteboard', 'blackboard'))) add(p.id, p.name, 'Landmarks', p.p);
  return out;
}
