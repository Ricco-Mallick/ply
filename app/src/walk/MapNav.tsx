// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
/* The map, game-HUD style: a round minimap that keeps the visitor in the middle and turns with them (heading up), and a
   full-screen map (M, or tap the minimap) that pans and zooms, switches between the twin's picture from above
   ("Satellite") and a clean plan drawn from the walking grid ("Map"), lists the named places and starts a route when
   one is tapped. Seats only show once zoomed in far enough to tell them apart. */
import { useEffect, useMemo, useRef, useState } from 'react';
import { Glass } from '../shared/Glass';
import type { Place } from '../lab/places';
import type { WalkEngine } from './engine';
import type { SceneManifest } from './scene';
import type { MapExtras } from './Walk';

type Style = 'sat' | 'map';
interface Base { img: CanvasImageSource; origin: [number, number]; cell: number; width: number; height: number }
const BLUE = '#1A73E8', RED = '#EA4335';
const CAT_COLOR: Record<string, string> = { Furniture: '#8E24AA', Exits: '#0F9D58', Storage: '#F4B400', Things: '#1A73E8' };
const isSeat = (p: Place) => p.id.startsWith('seat-');

/** The walking grid as a light, Google-style plan: walkable floor white, walls and furniture grey, edges outlined. */
function planFromGrid(engine: WalkEngine): Base | null {
  const g = engine.grid; if (!g) return null;
  const { width: w, height: h } = g.meta, up = 4;
  const c = document.createElement('canvas'); c.width = w * up; c.height = h * up; const x = c.getContext('2d')!;
  const small = document.createElement('canvas'); small.width = w; small.height = h; const sx = small.getContext('2d')!;
  const d = sx.createImageData(w, h);
  const blocked = (i: number, j: number) => i < 0 || j < 0 || i >= w || j >= h || !!g.data[j * w + i];
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
    const k = j * w + i, b = !!g.data[k];
    const edge = !b && (blocked(i - 1, j) || blocked(i + 1, j) || blocked(i, j - 1) || blocked(i, j + 1));
    d.data.set(b ? [196, 201, 209, 235] : edge ? [232, 236, 241, 255] : [255, 255, 255, 255], k * 4);
  }
  sx.putImageData(d, 0, 0);
  x.imageSmoothingEnabled = true; x.imageSmoothingQuality = 'high'; x.filter = 'blur(1.2px)'; x.drawImage(small, 0, 0, w * up, h * up);
  return { img: c, origin: g.meta.origin, cell: g.meta.cell / up, width: w * up, height: h * up };
}

function useBases(engine: WalkEngine, manifest: SceneManifest | null) {
  const [sat, setSat] = useState<Base | null>(null);
  const plan = useMemo(() => planFromGrid(engine), [engine.grid, engine.level]);  // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    let live = true; const t = manifest?.topview; setSat(null);
    if (t && (engine.levels.length < 2 || Math.abs(engine.floorY - (manifest?.floorY ?? 0)) < 1e-3)) {
      const im = new Image(); im.onload = () => { if (live) setSat({ img: im, origin: t.origin, cell: t.mpp, width: t.width, height: t.height }); }; im.src = t.image;
    }
    return () => { live = false; };
  }, [manifest, engine.level, engine.floorY, engine.levels.length]);
  return { sat, plan };
}

/** Rounded label chip at a screen point. */
function chip(x: CanvasRenderingContext2D, sx: number, sy: number, text: string, color: string, big = false) {
  x.font = `${big ? 600 : 500} ${big ? 12 : 10.5}px "Plus Jakarta Sans", system-ui, sans-serif`;
  const tw = x.measureText(text).width, pw = tw + 12, ph = big ? 20 : 17;
  x.fillStyle = 'rgba(255,255,255,.94)'; x.strokeStyle = 'rgba(60,64,67,.18)'; x.lineWidth = 1;
  x.beginPath(); x.roundRect(sx + 7, sy - ph / 2, pw, ph, ph / 2); x.fill(); x.stroke();
  x.fillStyle = '#202124'; x.textAlign = 'left'; x.textBaseline = 'middle'; x.fillText(text, sx + 13, sy + .5);
  x.fillStyle = color; x.strokeStyle = '#fff'; x.lineWidth = 2; x.beginPath(); x.arc(sx, sy, big ? 5.5 : 4.5, 0, 7); x.fill(); x.stroke();
}
function pin(x: CanvasRenderingContext2D, sx: number, sy: number) {
  x.fillStyle = RED; x.strokeStyle = '#fff'; x.lineWidth = 2;
  x.beginPath(); x.moveTo(sx, sy); x.bezierCurveTo(sx - 9, sy - 13, sx - 9, sy - 25, sx, sy - 25); x.bezierCurveTo(sx + 9, sy - 25, sx + 9, sy - 13, sx, sy); x.fill(); x.stroke();
  x.fillStyle = '#7f1d1d'; x.beginPath(); x.arc(sx, sy - 17, 3.2, 0, 7); x.fill();
}
/** The visitor: a blue dot with a white ring and a soft view cone, drawn pointing along `ang` (canvas radians). */
function me(x: CanvasRenderingContext2D, sx: number, sy: number, ang: number) {
  const gr = x.createRadialGradient(sx, sy, 0, sx, sy, 46); gr.addColorStop(0, 'rgba(26,115,232,.38)'); gr.addColorStop(1, 'rgba(26,115,232,0)');
  x.fillStyle = gr; x.beginPath(); x.moveTo(sx, sy); x.arc(sx, sy, 46, ang - .55, ang + .55); x.closePath(); x.fill();
  x.fillStyle = 'rgba(26,115,232,.18)'; x.beginPath(); x.arc(sx, sy, 13, 0, 7); x.fill();
  x.fillStyle = BLUE; x.strokeStyle = '#fff'; x.lineWidth = 2.5; x.beginPath(); x.arc(sx, sy, 7, 0, 7); x.fill(); x.stroke();
}
function routeLine(x: CanvasRenderingContext2D, pts: [number, number][], w: number) {
  if (pts.length < 2) return;
  x.lineCap = x.lineJoin = 'round';
  x.strokeStyle = '#fff'; x.lineWidth = w + 3; x.beginPath(); pts.forEach(([a, b], i) => i ? x.lineTo(a, b) : x.moveTo(a, b)); x.stroke();
  x.strokeStyle = BLUE; x.lineWidth = w; x.beginPath(); pts.forEach(([a, b], i) => i ? x.lineTo(a, b) : x.moveTo(a, b)); x.stroke();
}

export function MapNav({ engine, manifest, extras, places, onRoute }: {
  engine: WalkEngine; manifest: SceneManifest | null; extras?: MapExtras; places: Place[]; onRoute?: (id: string | null) => void;
}) {
  const { sat, plan } = useBases(engine, manifest);
  const [style, setStyle] = useState<Style>('sat');
  const [open, setOpen] = useState(false);
  const base = (style === 'sat' ? sat : plan) ?? sat ?? plan;
  const ex = useRef(extras); ex.current = extras;
  const pl = useRef(places); pl.current = places;
  const named = useMemo(() => places.filter(p => !isSeat(p)), [places]);
  const nm = useRef(named); nm.current = named;

  // the twin is hidden behind the full map: stop drawing it so the map has the GPU to itself
  useEffect(() => { engine.paused = open; return () => { engine.paused = false; }; }, [open, engine]);
  // M toggles the full map, Esc closes it
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null; if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.isContentEditable)) return;
      if (e.key === 'm' || e.key === 'M') { document.exitPointerLock?.(); setOpen(o => !o); }
      else if (e.key === 'Escape') setOpen(false);
    };
    addEventListener('keydown', k); return () => removeEventListener('keydown', k);
  }, []);

  // ---- the round minimap: visitor in the middle, heading up ----
  const mini = useRef<HTMLCanvasElement>(null); const S = 184, PPM = 13;  // px per metre
  useEffect(() => {
    if (!base || open) return; let raf = 0; const lastMini = { key: '', t: 0 };
    const draw = () => {
      raf = requestAnimationFrame(draw); const c = mini.current; if (!c) return;
      { const q = engine.state.pos, now = performance.now(), r = ex.current?.path, key = `${q.x.toFixed(2)},${q.z.toFixed(2)},${engine.state.yaw.toFixed(3)},${r?.length ?? 0},${r?.[r.length - 1]?.join() ?? ''},${style}`;
        if ((key === lastMini.key && now - lastMini.t < 1000) || now - lastMini.t < 33) return; lastMini.key = key; lastMini.t = now; }
      const x = c.getContext('2d')!, dpr = Math.min(2, devicePixelRatio); if (c.width !== S * dpr) { c.width = c.height = S * dpr; }
      x.setTransform(dpr, 0, 0, dpr, 0, 0); x.clearRect(0, 0, S, S);
      x.save(); x.beginPath(); x.arc(S / 2, S / 2, S / 2 - 1, 0, 7); x.clip();
      x.fillStyle = style === 'sat' ? '#0b0f17' : '#E8EAED'; x.fillRect(0, 0, S, S);
      const p = engine.state.pos, yaw = engine.state.yaw, cs = Math.cos(yaw), sn = Math.sin(yaw);
      const toS = (wx: number, wz: number): [number, number] => { const dx = (wx - p.x) * PPM, dz = (wz - p.z) * PPM; return [S / 2 + dx * cs - dz * sn, S / 2 + dx * sn + dz * cs]; };
      x.save(); x.translate(S / 2, S / 2); x.rotate(yaw); x.scale(PPM, PPM); x.translate(-p.x, -p.z);
      x.imageSmoothingEnabled = true; x.imageSmoothingQuality = 'high';
      x.drawImage(base.img, base.origin[0], base.origin[1], base.width * base.cell, base.height * base.cell); x.restore();
      const route = ex.current?.path; if (route && route.length > 1) routeLine(x, route.map(([a, b]) => toS(a, b)), 4);
      // only the few nearest names: a 184 px disc holds five labels before they pile up
      const near = nm.current.map(q => ({ q, d: Math.hypot(q.p[0] - p.x, q.p[2] - p.z) })).filter(o => o.d < (S / 2 - 18) / PPM).sort((a, b) => a.d - b.d).slice(0, 5);
      for (const { q } of near) { const [sx, sy] = toS(q.p[0], q.p[2]); chip(x, sx, sy, q.name.length > 16 ? q.name.slice(0, 15) + '…' : q.name, CAT_COLOR[q.cat] ?? BLUE); }
      const d = ex.current?.pins?.find(q => q.dest); if (d) { let [sx, sy] = toS(d.x, d.z); const r = Math.hypot(sx - S / 2, sy - S / 2), lim = S / 2 - 14; if (r > lim) { sx = S / 2 + (sx - S / 2) * lim / r; sy = S / 2 + (sy - S / 2) * lim / r; } pin(x, sx, sy); }
      me(x, S / 2, S / 2, -Math.PI / 2);
      x.restore();
      // ring and the north marker on it
      x.strokeStyle = 'rgba(255,255,255,.9)'; x.lineWidth = 3; x.beginPath(); x.arc(S / 2, S / 2, S / 2 - 2, 0, 7); x.stroke();
      const na = -Math.PI / 2 + yaw, nx = S / 2 + Math.cos(na) * (S / 2 - 11), ny = S / 2 + Math.sin(na) * (S / 2 - 11);
      x.fillStyle = '#202124'; x.beginPath(); x.arc(nx, ny, 9, 0, 7); x.fill(); x.fillStyle = '#fff'; x.font = '700 10px system-ui'; x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillText('N', nx, ny + .5);
    };
    draw(); return () => cancelAnimationFrame(raf);
  }, [base, open, engine, style]);

  // ---- the full map: north up, pan and zoom ----
  const big = useRef<HTMLCanvasElement>(null);
  const view = useRef({ cx: 0, cz: 0, k: 40, follow: true });
  const ptrs = useRef(new Map<number, { x: number; y: number }>()); const moved = useRef(0);
  const [zoomTick, setZoomTick] = useState(0);
  useEffect(() => {
    if (!open || !base) return;
    const c = big.current!; const r0 = c.getBoundingClientRect();
    const fit = Math.min(r0.width / (base.width * base.cell), r0.height / (base.height * base.cell)) * .92;
    view.current = { cx: base.origin[0] + base.width * base.cell / 2, cz: base.origin[1] + base.height * base.cell / 2, k: fit, follow: false };
    setZoomTick(t => t + 1);
  }, [open, base]);
  useEffect(() => {
    if (!open || !base) return; let raf = 0; const lastBig = { key: '', t: 0 };
    const draw = () => {
      raf = requestAnimationFrame(draw); const c = big.current; if (!c) return;
      { const q = engine.state.pos, v0 = view.current, r = ex.current?.path, now = performance.now(), cr = c.getBoundingClientRect();
        const key = `${v0.cx.toFixed(3)},${v0.cz.toFixed(3)},${v0.k.toFixed(2)},${q.x.toFixed(2)},${q.z.toFixed(2)},${engine.state.yaw.toFixed(3)},${r?.length ?? 0},${r?.[r.length - 1]?.join() ?? ''},${style},${cr.width}x${cr.height}`;
        if (key === lastBig.key && now - lastBig.t < 1000) return; lastBig.key = key; lastBig.t = now; }
      const r = c.getBoundingClientRect(), W = r.width, H = r.height, dpr = Math.min(2, devicePixelRatio);
      if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
      const x = c.getContext('2d')!; x.setTransform(dpr, 0, 0, dpr, 0, 0);
      const v = view.current, p = engine.state.pos; if (v.follow) { v.cx = p.x; v.cz = p.z; }
      const toS = (wx: number, wz: number): [number, number] => [W / 2 + (wx - v.cx) * v.k, H / 2 + (wz - v.cz) * v.k];
      x.fillStyle = style === 'sat' ? '#0b0f17' : '#E8EAED'; x.fillRect(0, 0, W, H);
      x.save(); x.translate(W / 2, H / 2); x.scale(v.k, v.k); x.translate(-v.cx, -v.cz); x.imageSmoothingEnabled = true; x.imageSmoothingQuality = 'high';
      x.drawImage(base.img, base.origin[0], base.origin[1], base.width * base.cell, base.height * base.cell); x.restore();
      const route = ex.current?.path; if (route && route.length > 1) routeLine(x, route.map(([a, b]) => toS(a, b)), 6);
      // seats, once they can be told apart
      if (v.k >= 34) for (const q of pl.current) if (isSeat(q)) {
        const [sx, sy] = toS(q.seat?.[0] ?? q.p[0], q.seat?.[2] ?? q.p[2]); if (sx < -20 || sy < -20 || sx > W + 20 || sy > H + 20) continue;
        const num = q.name.match(/^Chair (\d+)/)?.[1] ?? '';  // unique chair number, 1-102
        x.fillStyle = 'rgba(255,255,255,.92)'; x.strokeStyle = 'rgba(142,36,170,.9)'; x.lineWidth = 1.4; x.beginPath(); x.arc(sx, sy, v.k >= 60 ? 10 : 7.5, 0, 7); x.fill(); x.stroke();
        x.fillStyle = '#4A148C'; x.font = `600 ${(v.k >= 60 ? 9.5 : 7.5) * (num.length > 2 ? .82 : 1)}px system-ui`; x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillText(num, sx, sy + .5);
      }
      for (const q of nm.current) { const [sx, sy] = toS(q.p[0], q.p[2]); if (sx > -150 && sy > -30 && sx < W + 30 && sy < H + 30) chip(x, sx, sy, q.name, CAT_COLOR[q.cat] ?? BLUE, true); }
      const d = ex.current?.pins?.find(q => q.dest); if (d) { const [sx, sy] = toS(d.x, d.z); pin(x, sx, sy); }
      const [mx, my] = toS(p.x, p.z); me(x, mx, my, -Math.PI / 2 - engine.state.yaw);
      // scale bar
      const m = [1, 2, 5, 10, 20].find(s => s * v.k >= 70) ?? 20, bw = m * v.k;
      x.fillStyle = 'rgba(255,255,255,.9)'; x.fillRect(16, H - 34, bw + 16, 22); x.fillStyle = '#202124'; x.fillRect(24, H - 20, bw, 3);
      x.font = '600 10px system-ui'; x.textAlign = 'left'; x.textBaseline = 'alphabetic'; x.fillText(`${m} m`, 24, H - 24);
    };
    draw(); return () => cancelAnimationFrame(raf);
  }, [open, base, engine, style, zoomTick]);

  const zoomAt = (f: number, sx?: number, sy?: number) => {
    const c = big.current; if (!c) return; const r = c.getBoundingClientRect(), v = view.current;
    const px = (sx ?? r.left + r.width / 2) - r.left - r.width / 2, py = (sy ?? r.top + r.height / 2) - r.top - r.height / 2;
    const k2 = Math.max(6, Math.min(160, v.k * f)); v.cx += px / v.k - px / k2; v.cz += py / v.k - py / k2; v.k = k2; v.follow = false;
  };
  const hit = (cx: number, cy: number): Place | null => {
    const c = big.current; if (!c) return null; const r = c.getBoundingClientRect(), v = view.current;
    const wx = v.cx + (cx - r.left - r.width / 2) / v.k, wz = v.cz + (cy - r.top - r.height / 2) / v.k;
    let best: Place | null = null, bd = 16 / v.k;
    for (const q of pl.current) {
      if (isSeat(q) && v.k < 34) continue;
      const qx = q.seat?.[0] ?? q.p[0], qz = q.seat?.[2] ?? q.p[2], dd = Math.hypot(qx - wx, qz - wz); if (dd < bd) { bd = dd; best = q; }
    }
    return best;
  };
  const [toast, setToast] = useState<string | null>(null);
  useEffect(() => { if (!toast) return; const t = setTimeout(() => setToast(null), 2400); return () => clearTimeout(t); }, [toast]);

  if (!base) return null;
  return <>
    {!open && <Glass className="mapnav-mini" opts={{ radius: 999, shader: false }} style={{ position: 'fixed', right: 18, bottom: 24, left: 'auto', top: 'auto' }}>
      <button type="button" className="mapnav-mini-b" aria-label="Open the full map (M)" onClick={() => { document.exitPointerLock?.(); setOpen(true); }}>
        <canvas ref={mini} style={{ width: S, height: S }} />
      </button>
      <span className="mapnav-mini-hint mono">M · map</span>
      {engine.levels.length > 1 && <span className="map-floors">
        <button type="button" disabled={engine.level >= engine.levels.length - 1} aria-label="Go up a floor" onClick={() => engine.setLevel(engine.level + 1)}>▲</button>
        <button type="button" disabled={engine.level <= 0} aria-label="Go down a floor" onClick={() => engine.setLevel(engine.level - 1)}>▼</button>
      </span>}
    </Glass>}
    {open && <div className="mapnav-full" role="dialog" aria-label="Map">
      <canvas ref={big} className="mapnav-canvas"
        onWheel={e => { zoomAt(e.deltaY < 0 ? 1.15 : 1 / 1.15, e.clientX, e.clientY); }}
        onPointerDown={e => { (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId); ptrs.current.set(e.pointerId, { x: e.clientX, y: e.clientY }); moved.current = 0; }}
        onPointerMove={e => {
          const prev = ptrs.current.get(e.pointerId); if (!prev) return; const v = view.current;
          if (ptrs.current.size === 1) { v.cx -= (e.clientX - prev.x) / v.k; v.cz -= (e.clientY - prev.y) / v.k; v.follow = false; moved.current += Math.abs(e.clientX - prev.x) + Math.abs(e.clientY - prev.y); }
          else if (ptrs.current.size === 2) {
            const other = [...ptrs.current.entries()].find(([id]) => id !== e.pointerId)![1];
            const d0 = Math.hypot(prev.x - other.x, prev.y - other.y), d1 = Math.hypot(e.clientX - other.x, e.clientY - other.y);
            if (d0 > 0) zoomAt(d1 / d0, (e.clientX + other.x) / 2, (e.clientY + other.y) / 2); moved.current += 10;
          }
          ptrs.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
        }}
        onPointerUp={e => {
          ptrs.current.delete(e.pointerId);
          if (moved.current < 6) { const q = hit(e.clientX, e.clientY); if (q) { onRoute?.(q.id); setToast(`Route to ${q.name}`); } }
        }}
        onPointerCancel={e => { ptrs.current.delete(e.pointerId); }} />
      <Glass className="mapnav-bar" opts={{ radius: 16, shader: false }}>
        <div className="mapnav-seg" role="radiogroup" aria-label="Map style">
          <button type="button" role="radio" aria-checked={style === 'sat'} className={style === 'sat' ? 'on' : ''} disabled={!sat} onClick={() => setStyle('sat')}>Satellite</button>
          <button type="button" role="radio" aria-checked={style === 'map'} className={style === 'map' ? 'on' : ''} disabled={!plan} onClick={() => setStyle('map')}>Map</button>
        </div>
        <button type="button" className="mapnav-x" aria-label="Close the map (M)" onClick={() => setOpen(false)}>×</button>
      </Glass>
      <div className="mapnav-zoom">
        <Glass as="button" opts={{ radius: 12, shader: false, press: true }} aria-label="Zoom in" onClick={() => zoomAt(1.4)}>+</Glass>
        <Glass as="button" opts={{ radius: 12, shader: false, press: true }} aria-label="Zoom out" onClick={() => zoomAt(1 / 1.4)}>−</Glass>
        <Glass as="button" opts={{ radius: 12, shader: false, press: true }} aria-label="Centre on me" title="Centre on me" onClick={() => { const v = view.current; v.follow = true; v.k = Math.max(v.k, 40); }}>◎</Glass>
      </div>
      <Glass className="mapnav-legend" opts={{ radius: 14, shader: false }}>
        <b>Tap a place to go there</b><span>Zoom in on the seats to pick one · drag to pan · wheel or pinch to zoom · M or Esc to close</span>
      </Glass>
      {toast && <Glass className="mapnav-toast" opts={{ radius: 999, shader: false }}>{toast}</Glass>}
    </div>}
  </>;
}

/** The scan as points in the 3D view: off, over the splats, or alone. Hidden when the twin has no lidar.bin. */
export function LidarToggle({ engine, base }: { engine: WalkEngine; base: URL | null }) {
  const [has, setHas] = useState(false); const [mode, setMode] = useState<'off' | 'mix' | 'only'>('off'); const [busy, setBusy] = useState(false);
  const url = base ? new URL('lidar.bin', base).href : null;
  useEffect(() => { let live = true; if (!url) return; fetch(url, { method: 'HEAD' }).then(r => { if (live) setHas(r.ok); }).catch(() => {}); return () => { live = false; }; }, [url]);
  if (!has || !url) return null;
  const next = async () => {
    const m = mode === 'off' ? 'mix' : mode === 'mix' ? 'only' : 'off';
    if (m !== 'off' && !engine.lidar) { setBusy(true); const ok = await engine.loadLidar(url); setBusy(false); if (!ok) return; }
    engine.setLidarMode(m); setMode(m);
  };
  const label = busy ? 'LiDAR…' : mode === 'off' ? 'LiDAR' : mode === 'mix' ? 'LiDAR + twin' : 'LiDAR only';
  return <Glass as="button" className={`tour-btn pill ${mode !== 'off' ? 'on' : ''}`} opts={{ shader: false, press: true }} aria-pressed={mode !== 'off'}
    title="Show the laser scan: over the twin, then on its own, then off" onClick={next}>{label}</Glass>;
}
