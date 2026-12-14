// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
/* Turn-by-turn for AR: from the route (twin floor points, starting where the user stands) and which way the phone
   looks, the one line to show now. Pure, tested in test/arnav.test.mts. Yaw convention: 0 looks down -z, left is +. */
import { wrap, yawTo, type V2 } from './align.ts';

export interface Guidance { text: string; sub: string; left: number; arrived: boolean; turn: 'left' | 'right' | 'back' | 'straight' }

export const routeLength = (p: V2[]) => p.slice(1).reduce((s, q, i) => s + Math.hypot(q[0] - p[i][0], q[1] - p[i][1]), 0);

/** Distance from a point to a polyline, and the nearest point on it. */
export function nearestOnRoute(p: V2, route: V2[]): { d: number; at: V2 } {
  let bd = Infinity, at: V2 = route[0] ?? p;
  for (let i = 1; i < route.length; i++) {
    const a = route[i - 1], b = route[i], ab: V2 = [b[0] - a[0], b[1] - a[1]], L = ab[0] ** 2 + ab[1] ** 2;
    const t = L ? Math.max(0, Math.min(1, ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / L)) : 0, q: V2 = [a[0] + ab[0] * t, a[1] + ab[1] * t];
    const d = Math.hypot(p[0] - q[0], p[1] - q[1]); if (d < bd) { bd = d; at = q; }
  }
  return { d: bd, at };
}

const side = (d: number) => d > 0 ? 'left' : 'right';

export function guide(route: V2[] | null, yaw: number, dest: string, arriveM = .9): Guidance {
  if (!route || route.length < 2) return { text: 'No walkable route from here', sub: 'Step into open floor, or line up again', left: 0, arrived: false, turn: 'straight' };
  const left = routeLength(route);
  if (left < arriveM) return { text: `You're at ${dest}`, sub: 'Arrived', left, arrived: true, turn: 'straight' };
  const m = (x: number) => x < 10 ? `${x.toFixed(1)} m` : `${Math.round(x)} m`;
  // first: face the way the route starts
  const head = wrap(yawTo(route[0], route[1]) - yaw);
  if (Math.abs(head) > 2.2) return { text: 'Turn around', sub: `${dest} · ${m(left)}`, left, arrived: false, turn: 'back' };
  if (Math.abs(head) > .7) return { text: `Turn ${side(head)}`, sub: `${dest} · ${m(left)}`, left, arrived: false, turn: side(head) };
  // then: the next corner of the route
  const first = Math.hypot(route[1][0] - route[0][0], route[1][1] - route[0][1]);
  if (route.length > 2) {
    const d = wrap(yawTo(route[1], route[2]) - yawTo(route[0], route[1]));
    if (Math.abs(d) > .35 && first < 3) return { text: `${Math.abs(d) > .95 ? 'Turn' : 'Bear'} ${side(d)} in ${m(first)}`, sub: `${dest} · ${m(left)}`, left, arrived: false, turn: side(d) };
  }
  return { text: `Go straight ${m(route.length > 2 ? first : left)}`, sub: `${dest} · ${m(left)}`, left, arrived: false, turn: 'straight' };
}
