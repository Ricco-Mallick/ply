// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
/* Everything AR navigation needs from a twin: the manifest (?scene=, as the walkthrough), its walking grid, its places
   and a route planner. The planner is wrapped as a plain function so nav.ts never touches its insides. */
import { loadManifest, OccupancyGrid } from '../walk/scene';
import { loadPlaces } from '../walk/places-api';
import { Navigator } from '../lab/places';
import { RADIUS } from '../walk/walker';
import type { V2 } from './align';
import type { NavData, NavPlace } from './nav';
import type { NavFloor } from './floors';
import { landmarks } from './landmarks';

export async function loadNavData(): Promise<NavData> {
  const { manifest, base } = await loadManifest();
  const floorY = manifest.floorY ?? 0;
  let grid: OccupancyGrid | null = null;
  if (manifest.occupancy) { try { grid = (await OccupancyGrid.load(base, manifest.occupancy)).grid; } catch { grid = null; } }
  const read = await loadPlaces(base).catch(() => null);
  const found: NavPlace[] = (read?.places ?? []).map(p => ({ id: p.id, name: p.name, cat: p.cat, p: p.p, pinned: p.pinned, ai: p.ai ? { cls: p.ai.cls, conf: p.ai.conf } : undefined }));
  // the places people ask for (Stage, Doors at the back, Front row) first, built from what the detector found
  const b = manifest.bounds, box = b ? { min: [b.min[0], b.min[2]] as V2, max: [b.max[0], b.max[2]] as V2 }
    : grid ? { min: [grid.meta.origin[0], grid.meta.origin[1]] as V2, max: [grid.meta.origin[0] + grid.meta.width * grid.meta.cell, grid.meta.origin[1] + grid.meta.height * grid.meta.cell] as V2 } : null;
  const places: NavPlace[] = [...(box ? landmarks(found, box) : []), ...found];
  const nav = grid ? new Navigator(grid, RADIUS) : null;
  const plan = nav ? (from: V2, to: V2) => nav.route(from, to) : null;
  const free = nav ? (x: number, z: number): V2 | null => { const c = nav.nearestFree(x, z, nav.need(0, Math.SQRT1_2, 1)); return c ? nav.pos(c[0], c[1]) : null; } : null;
  const s = manifest.start?.position; let start: V2 = s ? [s[0], s[2]] : [0, 0];
  if (free) start = free(start[0], start[1]) ?? start;
  // several floors (manifest levels): each its own grid and planner; the stairs join them. The floor at the manifest's
  // floor height is the one the line-up starts on, and stands in for `grid` so a single-floor reader sees no change.
  let floors: NavFloor[] | undefined, startFloor = 0;
  if (manifest.levels && manifest.levels.length > 1) {
    floors = await Promise.all(manifest.levels.map(async L => {
      let g: OccupancyGrid | null = null;
      try { g = (await OccupancyGrid.load(base, L.occupancy)).grid; } catch { g = null; }
      const n = g ? new Navigator(g, RADIUS) : null;
      return { index: L.index, name: L.name, floorY: L.floorY, spawn: L.spawn, grid: g,
        plan: n ? (a: V2, b: V2) => n.route(a, b) : null,
        free: n ? (x: number, z: number): V2 | null => { const c = n.nearestFree(x, z, n.need(0, Math.SQRT1_2, 1)); return c ? n.pos(c[0], c[1]) : null; } : null };
    }));
    startFloor = Math.max(0, floors.findIndex(L => Math.abs(L.floorY - floorY) < 1e-3));
  }
  return { manifest, base, floorY, grid, places, plan, free, start, startYaw: manifest.start?.yaw ?? 0,
    ...(floors ? { floors, stairs: manifest.stairs ?? [], startFloor } : {}) };
}
