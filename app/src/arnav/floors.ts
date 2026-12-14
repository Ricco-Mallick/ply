// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
/* Several floors for AR navigation (a twin with manifest `levels`, pipeline plypipe/levels.py). Every floor shares the
   twin's x/z frame, so one line-up fit holds on all of them; what changes is the walking grid, and the height the
   route is drawn at. Pure (no three.js, no DOM) so test/arnav.test.mts runs it in Node. */
import { levelAt, routeAcross, type LevelInfo, type Stair } from '../walk/levels.ts';
import type { V2 } from './align.ts';
import type { GridLike } from './targets.ts';

export type FloorPlanner = (from: V2, to: V2) => V2[] | null;
export interface NavFloor extends LevelInfo {
  grid: (GridLike & { blocked(x: number, z: number): boolean }) | null;
  plan: FloorPlanner | null;
  free: ((x: number, z: number) => V2 | null) | null;
}
/** A route point: on a floor (level >= 0), or on a staircase (level -1, with its own height y). */
export interface FloorPoint { x: number; z: number; level: number; y?: number }

/** The floor a place stands on, from its height. */
export function floorOf(floors: readonly LevelInfo[], y: number): number { return levelAt(floors, y); }

/** A walk from one floor to another: each floor's own route, joined by the stairs. null when any leg has none. */
export function routeFloors(floors: readonly NavFloor[], stairs: readonly Stair[], from: { level: number; at: V2 }, to: { level: number; at: V2 }): FloorPoint[] | null {
  return routeAcross(level => floors[level]?.plan ?? null, stairs, from, to);
}

/** Twin height of a route point: its floor's, or the step's own on a staircase. */
export function pointHeight(floors: readonly LevelInfo[], p: FloorPoint): number {
  return p.level < 0 ? (p.y ?? 0) : floors[p.level]?.floorY ?? 0;
}

/** The floor the phone is on now. Only its height tracks floors: it went up or down by about the same as the floor it
    was lined up on, held at a similar height. Changes only past half a floor's rise, so a phone raised to aim does not
    flip it. `camY0` is the camera's height when the line-up finished, on floor `base`. */
export function floorFromHeight(floors: readonly LevelInfo[], base: number, camY0: number, camY: number, current: number): number {
  if (floors.length < 2 || !floors[base]) return current;
  const twinY = floors[base].floorY + (camY - camY0), next = levelAt(floors, twinY);
  if (next === current || !floors[current]) return next;
  const rise = Math.abs(floors[next].floorY - floors[current].floorY);
  return Math.abs(twinY - floors[current].floorY) > rise / 2 ? next : current;
}

/** The parts of a route to draw on one floor's map: its own points and the stairs that touch it, as polylines. */
export function routeOnFloor(route: readonly FloorPoint[], level: number): V2[][] {
  const out: V2[][] = []; let cur: V2[] = [];
  const flush = () => { if (cur.length > 1) out.push(cur); cur = []; };
  for (let i = 0; i < route.length;) {
    if (route[i].level >= 0) { if (route[i].level === level) cur.push([route[i].x, route[i].z]); else flush(); i++; continue; }
    let j = i; while (j < route.length && route[j].level < 0) j++;  // one staircase: route[i] to route[j - 1]
    if (route[i - 1]?.level === level || route[j]?.level === level) for (let k = i; k < j; k++) cur.push([route[k].x, route[k].z]);
    else flush();
    i = j;
  }
  flush();
  return out;
}
