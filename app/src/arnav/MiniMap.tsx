// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
/* A small top-down map of the twin for AR navigation: the walkable floor, the spot to aim at while lining up, then
   you (with the way the phone faces), the route and the destination. Twin -z is up. */
import { useEffect, useMemo, useRef } from 'react';
import type { ArNav } from './nav';
import { routeOnFloor } from './floors';

export function MiniMap({ nav, small = false }: { nav: ArNav; small?: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null), g = nav.grid;  // several floors: the one the phone is on
  // the floor, drawn once
  const floor = useMemo(() => {
    if (!g) return null; const { width: w, height: h } = g.meta, c = document.createElement('canvas'); c.width = w; c.height = h;
    const x = c.getContext('2d')!, img = x.createImageData(w, h);
    for (let k = 0; k < w * h; k++) { const free = !g.data[k], o = k * 4; img.data[o] = free ? 58 : 14; img.data[o + 1] = free ? 66 : 18; img.data[o + 2] = free ? 84 : 28; img.data[o + 3] = free ? 255 : 160; }
    x.putImageData(img, 0, 0); return c;
  }, [g]);
  useEffect(() => {
    const cv = ref.current; if (!cv || !g) return; const S = cv.width, x = cv.getContext('2d')!, m = g.meta;
    const W = m.width * m.cell, H = m.height * m.cell, k = S / Math.max(W, H), ox = (S - W * k) / 2, oz = (S - H * k) / 2;
    const P = (px: number, pz: number): [number, number] => [ox + (px - m.origin[0]) * k, oz + (pz - m.origin[1]) * k];
    x.clearRect(0, 0, S, S); x.imageSmoothingEnabled = false; if (floor) x.drawImage(floor, ox, oz, W * k, H * k);
    const dot = (p: [number, number], r: number, fill: string, ring = '') => { x.beginPath(); x.arc(p[0], p[1], r, 0, Math.PI * 2); x.fillStyle = fill; x.fill(); if (ring) { x.strokeStyle = ring; x.lineWidth = 2; x.stroke(); } };
    const wedge = (p: [number, number], yaw: number, r: number, fill: string) => { const fx = -Math.sin(yaw), fz = -Math.cos(yaw), a = Math.atan2(fz, fx); x.beginPath(); x.moveTo(p[0], p[1]); x.arc(p[0], p[1], r, a - .5, a + .5); x.closePath(); x.fillStyle = fill; x.fill(); };
    if (nav.phase === 'align' && nav.lineUp === 'photo' && nav.view) {
      // the spot to stand on and the way to face, pulsing; photos already matched in blue
      for (const m of nav.matches) dot(P(m.view.x, m.view.z), 4, '#5CE1E6');
      const v = nav.view, p = P(v.x, v.z); wedge(p, v.yaw, 34, 'rgba(255,107,0,.35)');
      dot(p, 7 + 2 * Math.sin(performance.now() / 200), '#FF6B00', '#fff');
    } else if (nav.phase === 'align') {
      nav.ask.forEach((t, i) => dot(P(t.x, t.z), i === nav.pairs.length ? 7 + 2 * Math.sin(performance.now() / 200) : 4, i < nav.pairs.length ? '#5CE1E6' : i === nav.pairs.length ? '#FF6B00' : '#8892a6', i === nav.pairs.length ? '#fff' : ''));
    }
    for (const seg of nav.floorRoute ? routeOnFloor(nav.floorRoute, nav.level) : nav.route && nav.route.length > 1 ? [nav.route] : []) { x.beginPath(); seg.forEach((q, i) => { const p = P(q[0], q[1]); if (i) x.lineTo(p[0], p[1]); else x.moveTo(p[0], p[1]); }); x.strokeStyle = '#FF6B00'; x.lineWidth = 3; x.lineJoin = 'round'; x.stroke(); }
    if (nav.dest && (nav.destFloor === null || nav.destFloor === nav.level)) dot(P(nav.dest.p[0], nav.dest.p[2]), 5, '#FFB15C', '#fff');
    if (nav.me && nav.fit) {
      const p = P(nav.me[0], nav.me[1]), a = nav.meYaw, fx = -Math.sin(a), fz = -Math.cos(a);
      x.beginPath(); x.moveTo(p[0], p[1]); x.arc(p[0], p[1], 22, Math.atan2(fz, fx) - .45, Math.atan2(fz, fx) + .45); x.closePath(); x.fillStyle = 'rgba(92,225,230,.28)'; x.fill();
      dot(p, 5, '#5CE1E6', '#fff');
    }
  });
  if (!g) return null;
  return <canvas ref={ref} className={`an-map ${small ? 'small' : ''}`} width={small ? 150 : 220} height={small ? 150 : 220} aria-label="Map of the room" />;
}
