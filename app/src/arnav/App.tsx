// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
import { useAnnnimate } from '../vendor/annnimate';
import { Cloud } from '../shared/Cloud';
/* The AR navigation page (/ply/nav.html?scene=...&to=...): pick how to run, allow the camera, line up, search a place,
   follow the line. Every failure says what to do next, and Rehearsal always works, so a demo never dead-ends. */
import { useEffect, useMemo, useRef, useState, useSyncExternalStore, type PointerEvent as RPE } from 'react';
import { capabilities, SimBackend, type Caps, type Mode } from './backends';
import { ArNav, type NavData, type NavPlace } from './nav';
import { loadNavData } from './load';
import { MiniMap } from './MiniMap';
import { photoOnScreen } from './views';

const Q = new URLSearchParams(location.search);
const BASE = import.meta.env.BASE_URL;

const MODES: Record<Mode, { name: string; line: string; needs: string }> = {
  xr: { name: 'World AR', line: 'Lines stay glued to the floor as you walk. Most accurate.', needs: 'Android phone with Chrome and Google Play Services for AR' },
  lite: { name: 'Compass AR', line: 'Camera plus the phone\'s gyro and step counter. Works on iPhone.', needs: 'Any phone camera; iPhone asks for motion access' },
  sim: { name: 'Rehearsal', line: 'The twin stands in for the camera, so you can try every step away from the room.', needs: 'Any device' },
};

function friendly(e: unknown, mode: Mode): string {
  const n = (e as { name?: string })?.name ?? '', m = (e as Error)?.message ?? String(e);
  if (!isSecureContext) return 'The camera only works on a secure (https) page. Open Ply from https://ricco.codes/ply/.';
  if (n === 'NotAllowedError' || /denied|declin|permission/i.test(m)) return mode === 'xr'
    ? 'Camera access for AR was declined. Tap the lock in the address bar, allow Camera, then start again.'
    : 'Camera or motion access was declined. Allow them for this site in your browser settings, then start again.';
  if (n === 'NotFoundError' || n === 'OverconstrainedError') return 'No rear camera was found on this device. Try Rehearsal instead.';
  if (n === 'NotSupportedError' || /not supported/i.test(m)) return `${MODES[mode].name} isn't supported on this device. Try ${mode === 'xr' ? 'Compass AR' : 'Rehearsal'} instead.`;
  return `${MODES[mode].name} could not start: ${m}`;
}

export function App() {
  const [data, setData] = useState<NavData | null>(null); const [loadErr, setLoadErr] = useState('');
  const [caps, setCaps] = useState<Caps | null>(null); const [err, setErr] = useState('');
  const [nav, setNav] = useState<ArNav | null>(null); const [busy, setBusy] = useState(false);
  const stage = useRef<HTMLDivElement>(null), ui = useRef<HTMLDivElement>(null);
  useEffect(() => { loadNavData().then(setData).catch(e => setLoadErr((e as Error).message)); capabilities().then(setCaps); }, []);
  const tick = useRef(0);
  useSyncExternalStore(cb => nav ? nav.on(() => { tick.current++; cb(); }) : () => {}, () => tick.current);

  const forced = Q.get('mode') as Mode | null;
  const best: Mode = forced && MODES[forced] ? forced : caps?.xr ? 'xr' : caps?.camera && caps.motion && !!('ontouchstart' in window) ? 'lite' : 'sim';
  const ok = (m: Mode) => m === 'sim' || (m === 'xr' ? !!caps?.xr : !!caps?.camera && !!caps?.motion);
  const start = async (m: Mode) => {
    if (!data || busy) return; setErr(''); setBusy(true);
    const n = new ArNav(m, data);
    const want = Q.get('to'); if (want) { const p = data.places.find(x => x.id === want) ?? n.find(want, 1)[0]; if (p) n.dest = p; }
    setNav(n);
    try { await n.start(stage.current!, ui.current!); n.backend.onEnd = () => setNav(null); }
    catch (e) { n.stop(); setNav(null); setErr(friendly(e, m)); }
    finally { setBusy(false); }
  };
  const leave = () => { nav?.stop(); setNav(null); };

  return (
    <>
      <div ref={stage} className="an-stage" />
      <div ref={ui} className={`an-ui ${nav ? 'live' : ''} ${nav?.mode ?? ''}`}>
        {!nav && <Intro data={data} loadErr={loadErr} caps={caps} best={best} ok={ok} err={err} busy={busy} onStart={start} />}
        {nav && <Live nav={nav} onLeave={leave} />}
      </div>
    </>
  );
}

function Intro({ data, loadErr, caps, best, ok, err, busy, onStart }: { data: NavData | null; loadErr: string; caps: Caps | null; best: Mode; ok: (m: Mode) => boolean; err: string; busy: boolean; onStart: (m: Mode) => void }) {
  const intro = useRef<HTMLElement>(null);
  useAnnnimate(intro);
  const order: Mode[] = [best, ...(['xr', 'lite', 'sim'] as Mode[]).filter(m => m !== best)];
  return (
    <main ref={intro} className="an-intro">
      <a className="an-brand mono" data-anm-text-scramble="" data-anm-trigger="load" data-anm-duration=".4" href={BASE}>PLY · AR navigation</a>
      <h1 data-anm-cinematic-text="" data-anm-trigger="load" data-anm-split="words" data-anm-direction="alternate" data-anm-distance="20">Find your way, on the camera.</h1>
      <p className="an-muted">{loadErr ? `This twin could not load: ${loadErr}` : data ? <>Twin: <b>{data.manifest.name}</b> · {data.places.length} places{data.plan ? '' : ' · no walking grid, so no routes'}</> : 'Loading the twin…'}</p>
      {caps?.ios && !caps.xr && <p className="an-note">iPhone Safari has no WebXR AR, so iPhone runs Compass AR: turning is exact, walking is estimated from your steps.</p>}
      <div className="an-modes">
        {order.map(m => (
          <button key={m} data-anm-3d-card-flip="" data-anm-scale="1.015" data-anm-max-tilt="8" className={`an-mode ${m === best ? 'best' : ''}`} disabled={!data || busy || !ok(m)} onClick={() => onStart(m)}>
            <span className="mono">{m === best ? 'Recommended' : ok(m) ? 'Also works' : 'Not on this device'}</span>
            <b>{MODES[m].name}</b><span>{MODES[m].line}</span><small>{MODES[m].needs}</small>
          </button>
        ))}
      </div>
      {err && <p className="an-err" role="alert">{err}</p>}
      <p className="an-muted small">Ply asks to use the camera{caps?.ios ? ' and motion sensors' : ''} only while this page is open. Nothing from the camera is recorded or uploaded.</p>
    </main>
  );
}

function Live({ nav, onLeave }: { nav: ArNav; onLeave: () => void }) {
  const t = nav.current, b = nav.backend, sim = b instanceof SimBackend ? b : null;
  return (
    <>
      <div className="an-top">
        <span className="an-pill mono">{MODES[nav.mode].name}{nav.fit ? ` · lined up${nav.lockedBy === 'sheet' ? ' to sheet' : nav.lockedBy === 'photo' ? ` to ${nav.matches.length > 1 ? `${nav.matches.length} photos` : 'a photo'}` : nav.fit.rms ? ` ±${nav.mode === 'lite' ? `${nav.fit.rms.toFixed(0)}°` : `${Math.round(nav.fit.rms * 100)} cm`}` : ''}` : ''}</span>
        <button className="an-x" onClick={onLeave} aria-label="Leave AR">×</button>
      </div>
      {sim && !sim.loaded && <div className="an-loading mono">{sim.progress >= 0 && <Cloud manifest={nav.data.manifest} base={nav.data.base} progress={sim.progress} />}{sim.progress < 0 ? 'The twin could not load' : `Loading twin ${Math.round(sim.progress * 100)}%`}</div>}
      {nav.phase === 'align' && nav.mode === 'lite' && <div className="an-cross" aria-hidden="true" />}
      {nav.phase === 'align' && nav.lineUp === 'photo' && nav.view && <PhotoLineUp nav={nav} />}
      {nav.phase === 'align' && nav.lineUp === 'points' && t && (
        <div className="an-card">
          <span className="mono">Line up · {nav.pairs.length + 1} of {nav.ask.length}</span>
          <b>{t.name}</b><span>{t.hint}{nav.mode === 'lite' ? ' Stand still while you aim at all three.' : ''}</span>
          {nav.floors && nav.pairs.length === 0 && <Floors nav={nav} label="Which floor are you on?" />}
          {nav.lock && <span className="mono an-muted">Or point at a printed Ply sheet: {nav.lock.state === 'seen' ? 'found, hold still' : 'looking'}</span>}
          <MiniMap nav={nav} />
          {nav.warning && <p className="an-warn">{nav.warning}</p>}
          <div className="an-row">
            <button className="an-btn" onClick={() => nav.capture()} disabled={b.hasHit && !b.hit}>{b.hasHit && !b.hit ? 'Finding floor…' : 'Here'}</button>
            <button className="an-btn ghost" onClick={() => nav.skip()}>Can't see it</button>
            {nav.pairs.length > 0 && <button className="an-btn ghost" onClick={() => nav.undo()}>Undo</button>}
            {nav.canFinish && nav.pairs.length < nav.ask.length && <button className="an-btn ghost" onClick={() => nav.finish()}>Use {nav.pairs.length}</button>}
            {nav.views.length > 0 && <button className="an-btn ghost" onClick={() => nav.usePhoto()}>Line up with a photo</button>}
          </div>
        </div>
      )}
      {nav.phase === 'pick' && <Pick nav={nav} />}
      {nav.phase === 'go' && nav.g && (
        <>
          <div className={`an-instr ${nav.g.arrived ? 'done' : ''}`}>
            <Arrow turn={nav.g.turn} arrived={nav.g.arrived} />
            <div><b>{nav.g.text}</b><span className="mono">{nav.g.sub}</span></div>
          </div>
          {nav.warning && <p className="an-warn floating">{nav.warning}</p>}
          <div className="an-bottom">
            <MiniMap nav={nav} small />
            <div className="an-col">
              {nav.floors && nav.destFloor !== null && nav.destFloor !== nav.level && <span className="mono an-muted">{nav.dest?.name} is on {nav.floors[nav.destFloor]?.name}: follow the line to the stairs</span>}
              {nav.floors && <Floors nav={nav} label="You are on" />}
              <button className="an-btn ghost" onClick={() => nav.stopRoute()}>Change place</button>
              <button className="an-btn ghost" onClick={() => nav.realign()}>Line up again</button>
            </div>
          </div>
        </>
      )}
      {sim && <Stick sim={sim} />}
    </>
  );
}

function Pick({ nav }: { nav: ArNav }) {
  const [q, setQ] = useState('');
  // nothing typed: the landmarks (Stage, the exits, the rows), not the first eight chairs
  const hits = useMemo(() => { const lm = nav.data.places.filter(p => p.id.startsWith('lm-')); return q.trim() ? nav.find(q, 8) : lm.length ? lm : nav.find('', 8); }, [q, nav]);
  return (
    <div className="an-card pick">
      <span className="mono">Lined up. Where to?</span>
      {nav.floors && <Floors nav={nav} label="You are on" />}
      <input className="an-search" value={q} onChange={e => setQ(e.target.value)} placeholder="Search: stage, doors, front row, seat 12…" aria-label="Search places" />
      {nav.warning && <p className="an-warn">{nav.warning}</p>}
      <div className="an-hits">
        {hits.map((p: NavPlace) => <button key={p.id} onClick={() => nav.go(p)}><b>{p.name}</b>{nav.floors && nav.floorOf(p) !== nav.level
          ? <span className="mono">{nav.floors[nav.floorOf(p)]?.name}</span>
          : nav.me && <span className="mono">{Math.hypot(p.p[0] - nav.me[0], p.p[2] - nav.me[1]).toFixed(1)} m</span>}</button>)}
        {!hits.length && <span className="an-muted">No place matches "{q}".</span>}
      </div>
      <div className="an-row">
        {nav.lockedBy === 'photo' && nav.views.length > nav.matches.length && <button className="an-btn ghost" onClick={() => nav.checkWithPhoto()}>Check with another photo</button>}
        <button className="an-btn ghost" onClick={() => nav.realign()}>Line up again</button>
      </div>
    </div>
  );
}

/** Line up with a capture photo: the photo lies see-through over the camera at the camera's own size, so it sits
    exactly on the room when the phone stands where it was taken and faces the same way. One tap does the rest. */
function PhotoLineUp({ nav }: { nav: ArNav }) {
  const v = nav.view!, b = nav.backend, url = new URL(v.image, nav.data.base).href;
  const [see, setSee] = useState(true), [op, setOp] = useState(.5);
  const [size, setSize] = useState<[number, number]>([innerWidth, innerHeight]);
  useEffect(() => { const r = () => setSize([innerWidth, innerHeight]); addEventListener('resize', r); return () => removeEventListener('resize', r); }, []);
  const L = photoOnScreen(v, size[0], size[1], b.fovY), checking = nav.matches.length > 0;
  const lost = b.tracking === 'lost' || !b.pos;
  // drag the photo onto the room (one finger) and pinch it to size (two): the phone need only stand near the spot
  const [off, setOff] = useState({ dx: 0, dy: 0, s: 1 }); const pts = useRef(new Map<number, [number, number]>()), last = useRef<{ c: [number, number]; d: number } | null>(null);
  useEffect(() => { setOff({ dx: 0, dy: 0, s: 1 }); }, [v]);
  const pad = useRef<HTMLDivElement>(null);
  useEffect(() => { const el = pad.current; if (!el) return; const stop = (e: Event) => e.preventDefault(); el.addEventListener('beforexrselect', stop); return () => el.removeEventListener('beforexrselect', stop); }, [see]);
  const gesture = () => { const p = [...pts.current.values()]; if (!p.length) return null; const c: [number, number] = [p.reduce((a, q) => a + q[0], 0) / p.length, p.reduce((a, q) => a + q[1], 0) / p.length]; return { c, d: p.length > 1 ? Math.hypot(p[0][0] - p[1][0], p[0][1] - p[1][1]) : 0 }; };
  const down = (e: RPE) => { (e.target as HTMLElement).setPointerCapture(e.pointerId); pts.current.set(e.pointerId, [e.clientX, e.clientY]); last.current = gesture(); };
  const move = (e: RPE) => {
    if (!pts.current.has(e.pointerId)) return; pts.current.set(e.pointerId, [e.clientX, e.clientY]); const g = gesture(), l = last.current; if (!g || !l) return;
    setOff(o => ({ dx: o.dx + g.c[0] - l.c[0], dy: o.dy + g.c[1] - l.c[1], s: g.d && l.d ? Math.min(2.5, Math.max(.4, o.s * g.d / l.d)) : o.s })); last.current = g;
  };
  const up = (e: RPE) => { pts.current.delete(e.pointerId); last.current = gesture(); };
  const F = size[1] / 2 / Math.tan(b.fovY / 2), depth = Math.min(6, Math.max(2, v.reach / 2));
  const match = () => nav.matchPhoto({ dYaw: Math.atan2(off.dx, F), forward: depth * (1 - 1 / off.s) });
  const moved = off.dx !== 0 || off.dy !== 0 || off.s !== 1;
  return (
    <>
      {see && <img className="an-ghost" src={url} alt="" style={{ left: L.left, top: L.top, width: L.width, height: L.height, opacity: op, transform: `translate(${off.dx}px, ${off.dy}px) scale(${off.s})` }} />}
      {see && <div ref={pad} className="an-drag" onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={up} />}
      <div className="an-card photo">
        <span className="mono">Line up · {checking ? 'check with a second photo' : 'one photo'}</span>
        <div className="an-photo-row">
          <MiniMap nav={nav} small />
          <div className="an-col">
            <b>Stand near the orange dot</b>
            <span>Face the way it points, phone upright. Then <b className="inline">drag the photo</b> onto the room (pinch if it looks bigger or smaller) and tap <b className="inline">It matches</b>. Close is good enough.</span>
          </div>
        </div>
        {see && <label className="an-op mono">See-through<input type="range" min=".15" max=".85" step=".05" value={op} onChange={e => setOp(+e.target.value)} /></label>}
        {!see && <img className="an-thumb" src={url} alt="The photo to match" />}
        {nav.warning && <p className="an-warn">{nav.warning}</p>}
        <div className="an-row">
          <button className="an-btn" onClick={match} disabled={lost}>{lost ? 'Finding the room…' : 'It matches'}</button>
          {moved && <button className="an-btn ghost" onClick={() => setOff({ dx: 0, dy: 0, s: 1 })}>Reset photo</button>}
          <button className="an-btn ghost" onClick={() => setSee(s => !s)}>{see ? 'Hide photo' : 'Show photo'}</button>
          {nav.views.length > 1 && <button className="an-btn ghost" onClick={() => nav.nextView()}>Other photo</button>}
          {checking ? <button className="an-btn ghost" onClick={() => { nav.phase = nav.dest ? 'go' : 'pick'; nav.emit(); }}>Skip</button>
            : <button className="an-btn ghost" onClick={() => nav.usePoints()}>Use floor points</button>}
        </div>
      </div>
    </>
  );
}

/** Several floors: which one the person is on. World AR follows the phone's height by itself; this corrects it, and
    before lining up it picks the spots to aim at. */
function Floors({ nav, label }: { nav: ArNav; label: string }) {
  const F = nav.floors; if (!F) return null;
  return (
    <div className="an-floors" role="group" aria-label={label}>
      <span className="mono an-muted">{label}</span>
      {F.map((L, i) => <button key={L.index} aria-pressed={i === nav.level} onClick={() => nav.setFloor(i)}>{L.name}</button>)}
    </div>
  );
}

function Arrow({ turn, arrived }: { turn: string; arrived: boolean }) {
  const r = arrived ? 0 : turn === 'left' ? -90 : turn === 'right' ? 90 : turn === 'back' ? 180 : 0;
  return <svg className="an-arrow" viewBox="0 0 48 48" aria-hidden="true">{arrived
    ? <path d="M12 25l8 8 16-17" fill="none" stroke="currentColor" strokeWidth="5" strokeLinecap="round" strokeLinejoin="round" />
    : <path transform={`rotate(${r} 24 24)`} d="M24 8l14 16h-9v16h-10v-16h-9z" fill="currentColor" />}</svg>;
}

/** Rehearsal's walking stick (bottom left); drag on the picture to look. */
function Stick({ sim }: { sim: SimBackend }) {
  const [k, setK] = useState<[number, number]>([0, 0]); const id = useRef<number | null>(null), c = useRef<[number, number]>([0, 0]);
  const set = (v: [number, number]) => { setK(v); sim.move = [v[0], -v[1]]; };
  return (
    <div className="an-stick" onPointerDown={e => { id.current = e.pointerId; (e.target as HTMLElement).setPointerCapture(e.pointerId); const r = e.currentTarget.getBoundingClientRect(); c.current = [r.left + r.width / 2, r.top + r.height / 2]; }}
      onPointerMove={e => { if (id.current !== e.pointerId) return; const dx = (e.clientX - c.current[0]) / 44, dy = (e.clientY - c.current[1]) / 44, l = Math.max(1, Math.hypot(dx, dy)); set([dx / l, dy / l]); }}
      onPointerUp={() => { id.current = null; set([0, 0]); }} onPointerCancel={() => { id.current = null; set([0, 0]); }}>
      <i style={{ transform: `translate(${k[0] * 30}px, ${k[1] * 30}px)` }} />
      <span className="mono">walk · drag picture to look</span>
    </div>
  );
}
