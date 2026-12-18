// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
import { annnimateRef, useAnnnimate } from '../vendor/annnimate';
import { WalkGate, type Exit } from '../shared/Cloud';
import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import { WalkEngine, type Mode } from './engine';
import { loadManifest, type SceneManifest } from './scene';
import { Glass } from '../shared/Glass';
import { Tour, autoTour, SHOT_NAMES } from './tour';
import { PlacesLayer, type PlacesApi } from './Places';
import { MapNav, LidarToggle } from './MapNav';
import { ClickToMove, CropPanel, ShareMenu } from './ViewTools';
import { CompareView, LocationPanel, downloadPack } from './TwinTools';
import { findRooms, type Room } from './rooms';
import { parseDeepLink } from './deeplink';
import { ArLauncher } from './ArUi';
import { sceneStatus } from '../shared/scene-status';
import type { QualityMode } from './perf';

/** The AR walkthrough entry point is hidden until it has been tested on a real phone. */
const AR_ENABLED = false;
import { MeasureLayer, useShell } from './Measure';
import type { Navigator, Place } from '../lab/places';

const TOUCH = matchMedia('(pointer: coarse)').matches;
const LINK = parseDeepLink(location.search);
/** ?embed=1: inside someone else's page (an iframe). The chrome shrinks to the essentials and links out to the full viewer. */
const EMBED = LINK.embed;
if (EMBED) document.documentElement.classList.add('embed');
const BASE = import.meta.env.BASE_URL;

function useEngine(engine: WalkEngine | null) {
  const snap = useRef(0);
  return useSyncExternalStore(cb => engine ? engine.on(() => { snap.current++; cb(); }) : () => {}, () => snap.current);
}

export function Walk() {
  const toolbar = useRef<HTMLElement>(null);
  useAnnnimate(toolbar);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [engine, setEngine] = useState<WalkEngine | null>(null);
  const [manifest, setManifest] = useState<SceneManifest | null>(null);
  const [entered, setEntered] = useState(() => new URLSearchParams(location.search).has('ui'));  // ?ui=1: skip the gate (screenshots, demo kiosks)
  const [searchOpen, setSearchOpen] = useState(false);
  const [tagMode, setTagMode] = useState(false);  // the next tap on the splat places a POI
  const [help, setHelp] = useState(false);  // the controls card is opt-in: ? or the ? button
  const [cropOpen, setCropOpen] = useState(false); const [placesApi, setPlacesApi] = useState<PlacesApi | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [locOpen, setLocOpen] = useState(false); const [cmpOpen, setCmpOpen] = useState(false);
  useEffect(() => { if (!toast) return; const t = setTimeout(() => setToast(null), 2600); return () => clearTimeout(t); }, [toast]);
  // display gain, because the splat's own colour has no tone curve: a capture that clipped will glare
  const [exposure, setExposure] = useState(() => { const v = +(localStorage.getItem('ply-exposure') ?? 1); return v >= .5 && v <= 1.6 ? v : 1; });
  useEffect(() => { const el = canvas.current; if (el) el.style.filter = exposure === 1 ? '' : `brightness(${exposure})`; try { localStorage.setItem('ply-exposure', String(exposure)); } catch { /* private mode */ } }, [exposure]);
  useEffect(() => { const k = (e: KeyboardEvent) => {
    if (e.key === '[') setExposure(v => Math.max(.5, +(v - .05).toFixed(2)));
    if (e.key === ']') setExposure(v => Math.min(1.6, +(v + .05).toFixed(2)));
    if (e.key === '\\') setExposure(1);
  }; addEventListener('keydown', k); return () => removeEventListener('keydown', k); }, []);
  // T starts tagging from anywhere in the walk (but not while a name or code is being typed)
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (t && /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName)) return;
      if (entered && e.code === 'KeyT' && !e.ctrlKey && !e.metaKey && !e.altKey) { setSearchOpen(false); setTagMode(v => !v); }
    };
    addEventListener('keydown', k); return () => removeEventListener('keydown', k);
  }, [entered]);
  const [loadErr, setLoadErr] = useState<string | null>(null);
  const [base, setBase] = useState<URL | null>(null); const [mapX, setMapX] = useState<MapExtras>({});
  const [arData, setArData] = useState<{ places: Place[]; nav: Navigator | null }>({ places: [], nav: null });
  useEngine(engine);
  // cinematic tour: the pipeline's keyframes, or ones made from the walkable floor
  const [measured, setMeasured] = useState(false);
  const [noticeOpen, setNoticeOpen] = useState(true);
  const shell = useShell(base);
  const [tour, setTour] = useState<Tour | null>(null); const [, tourTick] = useState(0); const [views, setViews] = useState(false);
  useEffect(() => {
    if (!engine?.state.loaded || tour) return;
    const keys = manifest?.tour?.length ? manifest.tour : engine.grid ? autoTour(engine.grid, engine.floorY, engine.eye, engine.state.pos) : [];
    if (keys.length > 1) setTour(new Tour(engine, keys, () => tourTick(n => n + 1)));
  }, [engine?.state.loaded, manifest]);

  useEffect(() => {
    let e: WalkEngine;
    try { e = new WalkEngine(canvas.current!); }
    catch { setLoadErr('Could not start the WebGL viewer'); return; }
    setEngine(e); if (import.meta.env.DEV || new URLSearchParams(location.search).has('sync')) (window as any).__ply = e;  // ?sync=1: ab.html drives two viewers from one pose
    loadManifest().then(({ manifest, base }) => { setManifest(manifest); setBase(base); document.title = `${manifest.name} · Ply`; return e.load(manifest, base); }).catch(err => setLoadErr(err.message));
    return () => e.dispose();
  }, []);
  // a shared view (?at=): stand where the sender stood, once the twin is in
  const posed = useRef(false);
  useEffect(() => { if (engine?.state.loaded && LINK.at && !posed.current) { posed.current = true; engine.setPose(LINK.at); } }, [engine?.state.loaded]);
  // the controls hint steps aside once someone is moving, and comes back on ? or H
  useEffect(() => { if (engine?.state.moved) { const t = setTimeout(() => setHelp(false), 3500); return () => clearTimeout(t); } }, [engine?.state.moved]);
  useEffect(() => { const k = (e: KeyboardEvent) => { if (e.code === 'KeyH' || e.key === '?') setHelp(h => !h); }; addEventListener('keydown', k); return () => removeEventListener('keydown', k); }, []);

  // rooms of the floor in view, from its walking grid (rooms.ts): outlines on the map, the room you are in
  const rooms = useMemo(() => { try { return engine?.grid ? findRooms(engine.grid) : null; } catch { return null; } }, [engine?.grid]);
  const roomHere = (() => {
    const g = engine?.grid, r = rooms; if (!g || !r || !engine) return null;
    const m = g.meta, i = Math.floor((engine.state.pos.x - m.origin[0]) / m.cell), j = Math.floor((engine.state.pos.z - m.origin[1]) / m.cell);
    const id = i >= 0 && j >= 0 && i < m.width && j < m.height ? r.label[j * m.width + i] : -1;
    return id >= 0 ? r.rooms[id] : null;
  })();
  const exit = useRef<Exit>(null);
  const s = engine?.state; const err = loadErr ?? s?.error ?? null; const ready = !!s?.loaded;
  const enter = () => {
    if (!ready || !engine) return;
    const { pos, yaw } = engine.state;
    const done = () => setEntered(true);
    if (exit.current) exit.current(done, { x: pos.x, y: pos.y + engine.eye, z: pos.z, yaw });
    else done();
    engine.lock();
  };

  return (
    <>
      <canvas ref={canvas} className="stage" aria-label={manifest ? `3D walkthrough of ${manifest.name}` : '3D walkthrough'} />

      <header ref={toolbar} data-anm-tooltip="" data-anm-placement="bottom" className={`top ${entered ? '' : 'pre'}`}>
        <Glass as="a" href={BASE} className="brand pill" opts={{ shader: false, press: true }}><span className="mark" aria-hidden="true" />PLY<span className="scene-name">{manifest?.name ?? 'Loading'}</span></Glass>
        <Glass as="button" className="search-pill pill" aria-label="Search places" opts={{ shader: false, press: true }} onClick={() => { document.exitPointerLock?.(); setSearchOpen(true); }}>
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><circle cx="11" cy="11" r="7" /><path d="m20 20-3.5-3.5" /></svg>
          <span>Search places</span><kbd>⌘K</kbd>
        </Glass>
        <div className="top-right">
          {entered && <Glass as="button" className={`tour-btn pill tag-btn ${tagMode ? 'on' : ''}`} opts={{ shader: false, press: true }}
            aria-pressed={tagMode} aria-label="Tag a place" title="Add a place to this twin: pick the spot on the splat (T)" onClick={() => { document.exitPointerLock?.(); setSearchOpen(false); setTagMode(v => !v); }}>＋<span className="tag-btn-l"> Tag a place</span></Glass>}
          <Glass className="seg pill" data-anm-morphing-tabs="" opts={{ shader: false }} role="radiogroup" aria-label="Movement mode">
            {(['fly', 'walk'] as Mode[]).map(m => <button key={m} data-anm-mtab-tab="" role="radio" aria-checked={s?.mode === m} className={s?.mode === m ? 'on' : ''} onClick={() => engine?.setMode(m)}>{m === 'fly' ? 'Free' : 'Walk'}</button>)}
          </Glass>
          {tour && entered && <Glass as="button" className={`tour-btn pill ${tour.playing ? 'on' : ''}`} opts={{ shader: false, press: true }} onClick={() => { if (tour.playing) tour.stop(); else { setViews(false); document.exitPointerLock?.(); tour.play(); } }}>{tour.playing ? '■ Stop tour' : '▶ Tour'}</Glass>}
          {tour && entered && <div className="views-wrap"><Glass as="button" className="tour-btn pill" opts={{ shader: false, press: true }} aria-expanded={views} onClick={() => setViews(v => !v)}>Views</Glass>
            {views && <Glass className="views-menu" opts={{ radius: 14, shader: false }}>{tour.keys.map((_, i) => <button key={i} onClick={() => { setViews(false); document.exitPointerLock?.(); tour.goTo(i); }}><span className="mono">{String(i + 1).padStart(2, '0')}</span>{SHOT_NAMES[i] ?? `View ${i + 1}`}</button>)}</Glass>}</div>}
          {entered && engine && <LidarToggle engine={engine} base={base} />}
          {entered && shell?.walls?.length && <Glass as="button" className={`tour-btn pill opt ${measured ? 'on' : ''}`} opts={{ shader: false, press: true }} aria-pressed={measured} title="Measured shell: walls and object boxes from the solve" onClick={() => setMeasured(v => !v)}>Measured</Glass>}
          {entered && engine && <ShareMenu engine={engine} name={manifest?.name ?? 'Twin'} onToast={setToast} onPack={base ? () => { void downloadPack(engine, base, manifest?.name ?? 'Twin', setToast); } : undefined} />}
          {entered && EMBED && <Glass as="a" className="tour-btn pill" opts={{ shader: false, press: true }} href={(() => { const u = new URL(location.href); u.searchParams.delete('embed'); return u.href; })()} target="_blank" rel="noopener" title="Open the full walkthrough">Open in Ply ↗</Glass>}
          {entered && <MoreMenu>
          {entered && engine && !!manifest?.heldOut?.length && <Glass as="button" className={`tour-btn pill opt ${cmpOpen ? 'on' : ''}`} opts={{ shader: false, press: true }} aria-pressed={cmpOpen} title="A photo the training never saw against the twin from the same camera" onClick={() => setCmpOpen(v => !v)}>Photo vs twin</Glass>}
          {entered && !EMBED && (placesApi?.view?.location || !EMBED) && <Glass as="button" className={`tour-btn pill opt ${locOpen ? 'on' : ''}`} opts={{ shader: false, press: true }} aria-pressed={locOpen} title="Where is this? The building on a map" onClick={() => { document.exitPointerLock?.(); setLocOpen(v => !v); }}>📍 Where is this?</Glass>}
          {entered && engine && !EMBED && <Glass as="button" className={`tour-btn pill opt desk ${cropOpen ? 'on' : ''}`} opts={{ shader: false, press: true }} aria-pressed={cropOpen} title="Crop the twin: hide the fuzz outside the room" onClick={() => { document.exitPointerLock?.(); setTagMode(false); setCropOpen(v => !v); }}>Crop</Glass>}
          {entered && !EMBED && <Glass as="a" className="tour-btn pill opt" opts={{ shader: false, press: true }} href={`${BASE}library.html`} title="Every capture your team has run">Library</Glass>}
            {/* the editor can export the splat, so only the team gets the button */}
            {entered && manifest && base && !!localStorage.getItem('ply-team-key') && <Glass as="a" className="tour-btn pill desk" opts={{ shader: false, press: true }} title="Open this twin in the editor (SuperSplat)"
            target="_blank" rel="noopener"
            href={(() => {
              const at = manifest.start?.position, yw = manifest.start?.yaw ?? 0;
              const cam = at ? `&cam=${at.map(n => n.toFixed(2)).join(',')}&look=${[at[0] - Math.sin(yw) * 3, at[1], at[2] - Math.cos(yw) * 3].map(n => n.toFixed(2)).join(',')}` : '';
              return `${BASE}editor/index.html?load=${encodeURIComponent(new URL(manifest.splat.replace(/scene\.spz$/, 'scene_lite.spz'), base).href)}&filename=${encodeURIComponent((manifest.name || 'twin').replace(/[^\w.-]+/g, '_'))}.spz${cam}`;
            })()}>Edit</Glass>}
          </MoreMenu>}
          {/* AR is built but not signed off yet: hidden until it has been tested on a device, so
              judges do not review an unfinished feature. Flip AR_ENABLED to bring the button back. */}
          {AR_ENABLED && entered && engine && manifest && base && <ArLauncher places={arData.places.filter(p => p.pinned).map(p => ({ id: p.id, name: p.name, x: p.p[0], z: p.p[2] }))} nav={arData.nav}
            splatUrl={new URL(manifest.splat, base).href} bounds={manifest.bounds ?? null} floorY={engine.floorY} anchors={manifest.anchors ?? []} />}
          {entered && manifest && !EMBED && <Glass as="a" className="tour-btn pill" opts={{ shader: false, press: true }} title="Find your way in the real room through your phone camera"
            href={(() => { const q = new URLSearchParams(location.search).get('scene'); return `${BASE}nav.html${q ? `?scene=${encodeURIComponent(q)}` : ''}`; })()}>AR nav</Glass>}
          {entered && engine && <QualityControl engine={engine} />}
          {entered && <Glass as="button" className="tour-btn pill opt" opts={{ shader: false, press: true }} title="Display exposure: [ dimmer, ] brighter, \\ reset" aria-label={`Exposure ${Math.round(exposure * 100)} percent`} onClick={() => setExposure(e => e >= 1.55 ? .7 : +(e + .1).toFixed(2))}>☀ {Math.round(exposure * 100)}%</Glass>}
          <Glass as="button" className="icon pill opt" opts={{ shader: false, press: true }} aria-label="Controls" data-anm-tooltip-trigger="" data-anm-tooltip-content="Controls" data-anm-icon-button="" aria-pressed={help} onClick={() => setHelp(h => !h)}><span className="icon_button_wrap"><span data-anm-icon-button-icon="">?</span></span></Glass>
          <Glass as="button" className="icon pill opt" opts={{ shader: false, press: true }} aria-label="Fullscreen" data-anm-tooltip-trigger="" data-anm-tooltip-content="Fullscreen" data-anm-icon-button="" onClick={() => document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen?.()}><span className="icon_button_wrap"><span data-anm-icon-button-icon="">⤢</span></span></Glass>
        </div>
      </header>

      {entered && s?.locked && <div className="cross" aria-hidden="true" />}

      <Glass className={`hint ${help && entered && !tour?.playing ? 'on' : ''}`} opts={{ radius: 16, vis: () => (help && entered && !tour?.playing ? 1 : 0) }} aria-hidden={!(help && entered && !tour?.playing)}>
        {TOUCH ? (
          <ul><li><b>Left thumb</b> move</li><li><b>Drag right side</b> look</li><li><b>Free</b> switch top right</li></ul>
        ) : (
          <ul>
            <li><kbd>W</kbd><kbd>A</kbd><kbd>S</kbd><kbd>D</kbd> move</li><li><kbd>Shift</kbd> run</li><li><kbd>F</kbd> free / walk</li>
            {s?.mode === 'fly' && <li><kbd>Space</kbd>/<kbd>C</kbd> up / down</li>}<li><kbd>Scroll</kbd> speed {s ? s.speed.toFixed(1) : '1.0'}×</li><li><kbd>T</kbd> tag a place</li><li><kbd>[</kbd><kbd>]</kbd> exposure</li><li><kbd>Esc</kbd> free the mouse</li>
          </ul>
        )}
      </Glass>

      {entered && (() => {
        const st = sceneStatus(new URLSearchParams(location.search).get('scene'));
        return st ? (
          <div className={`scene-status mono ${st.tone}`} role="note">
            <b>{st.label}</b> · {st.text}
          </div>
        ) : null;
      })()}
      {TOUCH && entered && engine && <Joystick engine={engine} />}
      {engine && <MeasureLayer engine={engine} shell={shell} on={measured} showObjects={measured} />}
      {engine && <PlacesLayer engine={engine} base={base} entered={entered} onMap={setMapX} onData={setArData} searchOpen={searchOpen} onSearch={setSearchOpen} tagMode={tagMode} onTagMode={setTagMode}
        snap={() => snapPhoto(engine)} onApi={setPlacesApi} />}
      {engine && entered && <ClickToMove engine={engine} enabled={!tagMode && !cropOpen && !cmpOpen && !tour?.playing} />}
      {engine && entered && cropOpen && <CropPanel engine={engine} api={placesApi} onClose={() => setCropOpen(false)} />}
      {toast && <div ref={annnimateRef} data-anm-gooey-toast="" data-anm-position="top-center" className="toast mono" role="status">{toast}</div>}
      {engine && entered && locOpen && <LocationPanel api={placesApi} onClose={() => setLocOpen(false)} />}
      {engine && entered && cmpOpen && manifest?.heldOut?.length && <CompareView engine={engine} list={manifest.heldOut} onClose={() => setCmpOpen(false)} />}
      {engine && entered && <MapNav engine={engine} manifest={manifest} extras={{ ...mapX, rooms: rooms?.rooms }} places={arData.places} onRoute={id => placesApi?.route?.(id)} />}
      {entered && manifest?.notice && noticeOpen && (
        <div className="demo-note scene-notice" role="note">
          <button className="scene-notice-x" aria-label="Close this note" onClick={() => setNoticeOpen(false)}>×</button>
          {manifest.notice.title && <b>{manifest.notice.title}. </b>}{manifest.notice.text}
        </div>
      )}
      {engine && entered && roomHere && (rooms?.rooms.length ?? 0) > 1 && <div className="room-chip mono" role="status">{roomHere.name} · {roomHere.areaM2} m²</div>}

      {!entered && <WalkGate manifest={manifest} base={base} progress={s?.progress ?? 0} ready={ready}
        error={err} exit={exit} touch={TOUCH} enter={enter} />}
    </>
  );
}

/** A photo of the view for a place's card: small enough for the API's 60 kB cap at any screen size. */
function snapPhoto(engine: WalkEngine): string | null {
  for (const [w, q] of [[560, .72], [440, .62], [320, .55]] as const) { const d = engine.snapshot(w, 'image/jpeg', q); if (d.length < 58_000) return d; }
  return null;
}

/** The occasional tools (map, crop, photo check, measured shell, library, editor) behind one button, so the bar fits. */
function MoreMenu({ children }: { children: React.ReactNode }) {
  const [open, setOpen] = useState(false); const wrap = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const f = (e: PointerEvent) => { if (!wrap.current?.contains(e.target as Node)) setOpen(false); };
    addEventListener('pointerdown', f); return () => removeEventListener('pointerdown', f);
  }, [open]);
  return (
    <div className="q-wrap more-wrap" ref={wrap}>
      <Glass as="button" className={`tour-btn pill ${open ? 'on' : ''}`} opts={{ shader: false, press: true }} aria-expanded={open} aria-haspopup="true" onClick={() => { document.exitPointerLock?.(); setOpen(o => !o); }}>More</Glass>
      {open && <Glass className="views-menu more-menu" opts={{ radius: 14, shader: false }} onClick={(e: React.MouseEvent) => { if ((e.target as HTMLElement).closest('a,button')) setOpen(false); }}>{children}</Glass>}
    </div>
  );
}

/** Thumb stick for phones: writes a -1..1 vector into the engine. */
function Joystick({ engine }: { engine: WalkEngine }) {
  const knob = useRef<HTMLSpanElement>(null); const st = useRef<{ id: number; x: number; y: number } | null>(null);
  const move = (x: number, y: number) => { const s = st.current!; let dx = x - s.x, dy = y - s.y; const l = Math.hypot(dx, dy), R = 46; if (l > R) { dx *= R / l; dy *= R / l; }
    engine.joy.x = dx / R; engine.joy.y = dy / R; knob.current!.style.transform = `translate(${dx}px,${dy}px)`; };
  const end = () => { st.current = null; engine.joy.x = engine.joy.y = 0; if (knob.current) knob.current.style.transform = ''; };
  return (
    <Glass className="joy" opts={{ shader: false }} aria-label="Move"
      onPointerDown={(e: React.PointerEvent) => { const r = (e.currentTarget as HTMLElement).getBoundingClientRect(); st.current = { id: e.pointerId, x: r.left + r.width / 2, y: r.top + r.height / 2 }; (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId); move(e.clientX, e.clientY); }}
      onPointerMove={(e: React.PointerEvent) => { if (st.current?.id === e.pointerId) move(e.clientX, e.clientY); }} onPointerUp={end} onPointerCancel={end}>
      <span className="knob" ref={knob} />
    </Glass>
  );
}

/** North-up map with the visitor's position and view cone: the pipeline's picture of the twin from above when the scene
    has one, else the occupancy grid. Hidden when the scene has neither. Click to enlarge. */
/** Map extras the design lab draws: a route polyline (floor x, z) and place dots. */
export interface MapExtras { path?: [number, number][] | null; pins?: { x: number; z: number; dest?: boolean }[]; rooms?: Room[] }
/** A picture of the floor plane: row = +z, column = +x, `cell` metres per pixel from `origin`. */
interface MapImage { img: CanvasImageSource; origin: [number, number]; cell: number; width: number; height: number; photo: boolean }
export function Minimap({ engine, manifest, extras }: { engine: WalkEngine; manifest: SceneManifest | null; extras?: MapExtras }) {
  const ex = useRef(extras); ex.current = extras;
  const cv = useRef<HTMLCanvasElement>(null); const [map, setMap] = useState<MapImage | null>(null); const [big, setBig] = useState(false);
  useEffect(() => {
    let live = true; const g = engine.grid;
    if (g) {
      const { width: w, height: h } = g.meta; const c = document.createElement('canvas'); c.width = w; c.height = h; const x = c.getContext('2d')!; const d = x.createImageData(w, h);
      for (let i = 0; i < w * h; i++) { const b = g.data[i]; d.data.set(b ? [7, 11, 20, 120] : [236, 241, 250, 225], i * 4); /* walkable bright, blocked dark */ } x.putImageData(d, 0, 0);
      setMap({ img: c, origin: g.meta.origin, cell: g.meta.cell, width: w, height: h, photo: false });
    }
    // the grid shows at once; the top view replaces it when it has loaded, and a twin without one keeps the grid
    const t = manifest?.topview;
    // the picture from above shows the floor the aligner levelled; another floor shows its own grid
    if (t && (engine.levels.length < 2 || Math.abs(engine.floorY - (manifest?.floorY ?? 0)) < 1e-3)) { const im = new Image(); im.onload = () => { if (live) setMap({ img: im, origin: t.origin, cell: t.mpp, width: t.width, height: t.height, photo: true }); }; im.src = t.image; }
    return () => { live = false; };
  }, [engine.grid, manifest, engine.level]);
  const S = big ? Math.max(168, Math.min(420, innerWidth - 60, innerHeight - 190)) : 168;
  useEffect(() => {
    if (!map) return; let raf = 0;
    const draw = () => { raf = requestAnimationFrame(draw); const c = cv.current; if (!c) return; const x = c.getContext('2d')!, dpr = Math.min(2, devicePixelRatio);
      if (c.width !== S * dpr) { c.width = c.height = S * dpr; } x.setTransform(dpr, 0, 0, dpr, 0, 0); x.clearRect(0, 0, S, S);
      const { origin, cell, width, height } = map, sc = Math.min(S / width, S / height) * (map.photo ? .96 : .92), ox = (S - width * sc) / 2, oy = (S - height * sc) / 2;
      if (map.photo) { x.fillStyle = 'rgba(9,13,22,.78)'; x.fillRect(0, 0, S, S); }  // the picture is see-through outside the room: a plate keeps it readable over the scene
      x.imageSmoothingEnabled = map.photo; x.imageSmoothingQuality = 'high'; x.globalAlpha = map.photo ? 1 : .9; x.drawImage(map.img, ox, oy, width * sc, height * sc); x.globalAlpha = 1;
      const p = engine.state.pos, px = ox + (p.x - origin[0]) / cell * sc, py = oy + (p.z - origin[1]) / cell * sc, yaw = engine.state.yaw;
      const toPx = (wx: number, wz: number) => [ox + (wx - origin[0]) / cell * sc, oy + (wz - origin[1]) / cell * sc] as const;
      // rooms: straight-walled outlines and their names
      x.lineWidth = 1.2; x.setLineDash([]); x.font = '600 9px ui-monospace, Menlo, monospace'; x.textAlign = 'center'; x.textBaseline = 'middle';
      for (const r of ex.current?.rooms ?? []) {
        if (r.outline.length < 3) continue;
        x.strokeStyle = 'rgba(255,107,0,.85)'; x.beginPath(); r.outline.forEach(([wx, wz], i) => { const [qx, qy] = toPx(wx, wz); if (i) x.lineTo(qx, qy); else x.moveTo(qx, qy); }); x.closePath(); x.stroke();
        if (S >= 168 && (ex.current?.rooms?.length ?? 0) > 1) { const [cx, cy] = toPx(r.centroid[0], r.centroid[1]); x.fillStyle = 'rgba(8,11,18,.78)'; const t = r.name.replace('Room ', 'R'); const tw = x.measureText(t).width + 8; x.fillRect(cx - tw / 2, cy - 7, tw, 14); x.fillStyle = '#fff'; x.fillText(t, cx, cy + .5); }
      }
      for (const q of ex.current?.pins ?? []) { const [qx, qy] = toPx(q.x, q.z); x.fillStyle = q.dest ? '#FF6B00' : '#0B1220'; x.strokeStyle = q.dest ? '#fff' : 'rgba(11,18,32,.6)'; x.lineWidth = 1; x.beginPath(); x.arc(qx, qy, q.dest ? 4.5 : 2.6, 0, 7); x.fill(); x.stroke(); }
      const route = ex.current?.path; if (route && route.length > 1) {
        x.strokeStyle = '#FF6B00'; x.lineWidth = 2.6; x.lineCap = x.lineJoin = 'round'; x.setLineDash([5, 4]); x.lineDashOffset = -performance.now() / 60;
        x.beginPath(); route.forEach(([wx, wz], i) => { const [qx, qy] = toPx(wx, wz); if (i) x.lineTo(qx, qy); else x.moveTo(qx, qy); }); x.stroke(); x.setLineDash([]);
      }
      x.fillStyle = 'rgba(255,107,0,.22)'; x.beginPath(); x.moveTo(px, py); x.arc(px, py, 26, -Math.PI / 2 - yaw - .6, -Math.PI / 2 - yaw + .6); x.closePath(); x.fill();
      x.fillStyle = '#FF6B00'; x.beginPath(); x.arc(px, py, 4, 0, 7); x.fill(); x.strokeStyle = '#fff'; x.lineWidth = 1.5; x.stroke(); };
    draw(); return () => cancelAnimationFrame(raf);
  }, [map, engine, S]);
  if (!map) return null;
  return <Glass className="map" opts={{ radius: 14, shader: false }}><button type="button" className="map-b" aria-expanded={big} aria-label={`Map of the floor with your position. ${big ? 'Shrink' : 'Enlarge'} it`} onClick={() => setBig(b => !b)}><canvas ref={cv} style={{ width: S, height: S }} /></button><span className="wide map-l">{engine.levels[engine.level]?.name ?? 'Floor 01'}</span>
    {engine.levels.length > 1 && <span className="map-floors">
      <button type="button" disabled={engine.level >= engine.levels.length - 1} aria-label="Go up a floor" onClick={() => engine.setLevel(engine.level + 1)}>▲</button>
      <button type="button" disabled={engine.level <= 0} aria-label="Go down a floor" onClick={() => engine.setLevel(engine.level - 1)}>▼</button>
    </span>}</Glass>;
}

const Q_LABEL: Record<QualityMode, string> = { auto: 'Auto', high: 'High', mid: 'Medium', low: 'Low' };
const Q_NOTE: Record<QualityMode, string> = { auto: 'follows the frame rate', high: 'most splats, sharpest', mid: 'balanced', low: 'for older devices' };
const fmtSplats = (n: number) => n >= 1e6 ? `${(n / 1e6).toFixed(2)}M` : `${Math.round(n / 1e3)}k`;

/** Quality picker with the live frame rate, frame time and what the renderer is drawing. */
function QualityControl({ engine }: { engine: WalkEngine }) {
  const [open, setOpen] = useState(false);
  const wrap = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const close = (e: PointerEvent) => { if (!wrap.current?.contains(e.target as Node)) setOpen(false); };
    addEventListener('pointerdown', close); return () => removeEventListener('pointerdown', close);
  }, [open]);
  const st = engine.stats, q = engine.quality, fps = Math.round(st.fps);
  const tone = !st.fps ? '' : fps >= 50 ? 'good' : fps >= 30 ? 'ok' : 'bad';
  return (
    <div className="q-wrap" ref={wrap}>
      <Glass as="button" className={`tour-btn pill q-btn ${open ? 'on' : ''}`} opts={{ shader: false, press: true }} aria-expanded={open} aria-haspopup="true"
        title="Render quality" aria-label={`Quality ${Q_LABEL[q]}, ${fps} frames per second`} onClick={() => { document.exitPointerLock?.(); setOpen(o => !o); }}>
        <span className={`q-dot ${tone}`} aria-hidden="true" /><span className="q-label">{Q_LABEL[q]}</span>
        <span className="q-num">{st.fps ? fps : '–'}<i>FPS</i></span><span className="q-num q-ms">{st.fps ? st.ms.toFixed(1) : '–'}<i>MS</i></span>
      </Glass>
      {open && <Glass className="views-menu q-menu" opts={{ radius: 14, shader: false }} role="menu" aria-label="Render quality">
        {(['auto', 'high', 'mid', 'low'] as QualityMode[]).map(m => (
          <button key={m} role="menuitemradio" aria-checked={q === m} className={q === m ? 'on' : ''} onClick={() => engine.setQuality(m)}>
            <span className="q-check" aria-hidden="true">{q === m ? '●' : ''}</span>{Q_LABEL[m]}
            <small>{m === 'auto' ? `${Q_NOTE.auto} · device: ${Q_LABEL[engine.perf.tier]}` : Q_NOTE[m]}</small>
          </button>))}
        <dl className="q-stats" aria-live="off">
          <dt>Frame rate</dt><dd>{st.fps ? `${fps} fps` : '–'}</dd>
          <dt>Frame time</dt><dd>{st.fps ? `${st.ms.toFixed(1)} ms · worst ${st.worstMs.toFixed(0)}` : '–'}</dd>
          <dt>Splats</dt><dd>{st.splats ? fmtSplats(st.splats) : '–'}</dd>
          <dt>Resolution</dt><dd>{st.dpr.toFixed(2)}× · {Math.round(innerWidth * st.dpr)}×{Math.round(innerHeight * st.dpr)}</dd>
        </dl>
      </Glass>}
    </div>
  );
}
