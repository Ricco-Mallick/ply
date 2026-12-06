// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
/* Full-screen AR view of the coverage check (lib/coverageAr.ts): lock onto the printed sheet, then walk to the
   numbered rings and film the red walls. */
import { useEffect, useRef, useState, useSyncExternalStore } from 'react';
import { CoverageAr } from '../lib/coverageAr';
import type { Preview } from '../lib/backend';

export function CoverageArView({ preview, onClose }: { preview: Preview; onClose: () => void }) {
  const hud = useRef<HTMLDivElement>(null);
  const [ar, setAr] = useState<CoverageAr | null>(null); const [err, setErr] = useState<string | null>(null);
  const tick = useRef(0); useSyncExternalStore(cb => ar ? ar.on(() => { tick.current++; cb(); }) : () => {}, () => tick.current);
  const gaps = preview.coverage?.gaps ?? [], anchors = preview.anchors ?? [];
  const start = async () => {
    setErr(null); const a = new CoverageAr(gaps, anchors);
    try { await a.start(hud.current!); setAr(a); } catch (e) { setErr(`AR could not start: ${(e as Error).message}. It needs Chrome on an ARCore Android phone.`); }
  };
  useEffect(() => () => { ar?.stop(); }, [ar]);
  const s = ar?.stats, ids = anchors.map(a => `#${a.id}`).join(', ');
  const tip = !s ? '' : s.tracking !== 'ok' ? 'Move the phone slowly so it can find the floor'
    : s.lock === 'searching' ? `Point the camera at the Ply sheet (${ids}) from a step or two away`
    : s.lock === 'seen' ? `Hold still on the sheet…${s.spreadCm != null ? ` (${s.spreadCm} cm)` : ''}`
    : !gaps.length ? 'Locked. No walls to film again.'
    : s.nearest ? `Walk to ring ${s.nearest.n} (${s.nearest.dist.toFixed(1)} m), face the red wall, pan slowly side to side` : 'Locked';
  return (
    <main className="arscan covar">
      <div ref={hud} className="ar-hud" hidden={!ar}>
        {s && <>
          <div className="ah-top">
            <span className={`ah-pill mono ${s.lock === 'locked' ? 'ok' : s.tracking}`}><i />{s.lock === 'locked' ? 'Locked to the sheet' : s.lock === 'seen' ? 'Sheet found' : 'Looking for the sheet'}</span>
            {s.lock === 'locked' && <button className="ah-pill mono" onClick={() => ar!.relock()}>Lock again</button>}
            <button className="ah-x" onClick={() => { ar?.stop(); setAr(null); onClose(); }} aria-label="Close AR">×</button>
          </div>
          <div className="ah-bottom"><p className="ah-tip">{tip}</p>
            {s.lock === 'locked' && <p className="ah-tip mono dim">Green outline on the paper = everything is in place. If it is off, tap Lock again.</p>}</div>
        </>}
      </div>
      {!ar && <div className="ar-intro">
        <h2 className="wide">Walls to film again, in AR</h2>
        {anchors.length
          ? <p>Stand near the printed sheet you filmed at the start ({ids}). Point the camera at it until it locks, then the red curtains show the walls to film again and the numbered rings show where to stand.</p>
          : <p>This capture has no printed sheet in it, so the phone cannot place the walls. Print the sheet, tape it at the entrance, film it for a few seconds at the start of the next capture, and run the check again.</p>}
        {err && <p className="msg bad" role="alert">{err}</p>}
        <div className="row">
          {anchors.length > 0 && <button className="btn" onClick={start}>Start AR</button>}
          <a className="btn ghost" href={`${import.meta.env.BASE_URL}ply-anchor-0.pdf`} download>Print the sheet (PDF)</a>
          <button className="btn ghost" onClick={onClose}>Back</button>
        </div>
      </div>}
    </main>
  );
}
