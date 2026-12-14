// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
/* Everything AR navigation needs from a twin: the manifest (?scene=, as the walkthrough), its walking grid, its places
   and a route planner. The planner is wrapped as a plain function so nav.ts never touches its insides. */
import { loadManifest, OccupancyGrid } from '../walk/scene';
import { loadPlaces } from '../walk/places-api';
import { Navigator } from '../lab/places';
import { RADIUS } from '../walk/walker';
import type { V2 } from './align';
import type { NavData, NavPlace } from './nav';

export async function loadNavData(): Promise<NavData> {
  const { manifest, base } = await loadManifest();
  const floorY = manifest.floorY ?? 0;
  let grid: OccupancyGrid | null = null;
  if (manifest.occupancy) { try { grid = (await OccupancyGrid.load(base, manifest.occupancy)).grid; } catch { grid = null; } }
  const read = await loadPlaces(base).catch(() => null);
  const places: NavPlace[] = (read?.places ?? []).map(p => ({ id: p.id, name: p.name, cat: p.cat, p: p.p, pinned: p.pinned, ai: p.ai ? { cls: p.ai.cls, conf: p.ai.conf } : undefined }));
  const nav = grid ? new Navigator(grid, RADIUS) : null;
  const plan = nav ? (from: V2, to: V2) => nav.route(from, to) : null;
  const free = nav ? (x: number, z: number): V2 | null => { const c = nav.nearestFree(x, z, nav.need(0, Math.SQRT1_2, 1)); return c ? nav.pos(c[0], c[1]) : null; } : null;
  const s = manifest.start?.position; let start: V2 = s ? [s[0], s[2]] : [0, 0];
  if (free) start = free(start[0], start[1]) ?? start;
  return { manifest, base, floorY, grid, places, plan, free, start, startYaw: manifest.start?.yaw ?? 0 };
}
