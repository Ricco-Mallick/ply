// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
import { memo, useEffect, useImperativeHandle, useLayoutEffect, useRef, useState, type Ref } from 'react';
import { gsap } from 'gsap';
import { SplitText } from 'gsap/SplitText';
import type { SceneManifest } from '../walk/scene';
import { drawRoom, prepareRoom, type CloudState } from './pointcloud-loader';
import { deadline, reduced } from './digits';
import { init as scramble } from '../vendor/annnimate/text-scramble';
import './cloud.css';

export type Exit = (done: () => void, target?: CloudState['target']) => void;
type Props = {
  manifest: SceneManifest | null;
  base: URL | null;
  progress: number;
  ready?: boolean;
  exit?: Ref<Exit>;
};

function useCloud({ manifest, base, progress, ready, exit }: Props, cinematic: boolean) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const state = useRef<CloudState>({ progress: 0, still: reduced.matches, push: 0, burst: 0, flash: 0 });
  const timeline = useRef<gsap.core.Timeline | null>(null);
  const [still, setStill] = useState(reduced.matches);
  const [status, setStatus] = useState<'pending' | 'active' | 'failed'>('pending');
  const [stats, setStats] = useState({ p: 0, points: 0, frames: 0 });
  const actual = ready ? 1 : Math.min(.99, Math.max(0, progress));

  useLayoutEffect(() => {
    state.current.progress = actual;
  }, [actual]);

  useEffect(() => {
    if (!manifest || !base) return;
    const controller = new AbortController();
    const motion = state.current;
    let dispose: (() => void) | undefined;
    const fail = () => {
      dispose?.();
      dispose = undefined;
      setStatus('failed');
      timeline.current?.progress(1);
    };
    const change = () => {
      motion.still = reduced.matches;
      setStill(motion.still);
      if (motion.still || document.hidden) timeline.current?.progress(1);
      motion.refresh?.();
    };
    reduced.addEventListener('change', change);
    document.addEventListener('visibilitychange', change);
    change();
    const phone = !exit || matchMedia('(max-width: 700px), (pointer: coarse)').matches;
    const count = phone ? 25000 : 90000;
    prepareRoom(manifest, base, count, controller.signal)
      .then(room => {
        if (controller.signal.aborted) return;
        dispose = drawRoom(canvas.current!, room, motion, cinematic, (p, points, frames) => {
          setStats({ p, points, frames });
          setStatus('active');
        }, fail);
      })
      .catch(() => { if (!controller.signal.aborted) fail(); });
    return () => {
      controller.abort();
      dispose?.();
      document.removeEventListener('visibilitychange', change);
      reduced.removeEventListener('change', change);
      timeline.current?.kill();
    };
  }, [manifest, base, cinematic, exit]);

  useImperativeHandle(exit, () => (done, target) => {
    if (status !== 'active' || reduced.matches || document.hidden) return done();
    if (timeline.current) return;
    const gate = canvas.current!.closest('.gate')!;
    const motion = state.current;
    motion.target = target;
    timeline.current = gsap.timeline({ onComplete: done })
      .to(gate.querySelectorAll('.gate-inner,.cloud-stats,.cloud-brand'), { opacity: 0, y: 12, duration: .32 }, 0)
      .to(motion, { push: 1, duration: 1.15, ease: 'power2.inOut' }, 0)
      .to(motion, { burst: 1, duration: .88, ease: 'power2.in' }, .14)
      .to(motion, { flash: 1, duration: .17, yoyo: true, repeat: 1 }, .39)
      .to(gate, { autoAlpha: 0, duration: .53, ease: 'power2.inOut' }, .67);
  }, [status]);

  return { canvas, failed: status === 'failed', active: status === 'active', ...stats, p: still ? actual : stats.p, actual };
}

const format = new Intl.NumberFormat('en-US');

// One clipped cell per place. The previous glyph is decorative and the new
// one stays in normal flow even when CSS motion is disabled or interrupted.
const Digits = memo(function Digits({ value }: { value: number }) {
  const text = format.format(value);
  const previous = useRef(text);
  useLayoutEffect(() => { previous.current = text; }, [text]);
  return <span className="cloud-number">{Array.from(text, (c, i) => {
    const place = text.length - i;
    const from = previous.current.at(-place);
    return <span key={place}>{c === ',' ? c :
      <span key={c} data-from={from && from !== c ? from : undefined}>{c}</span>}
    </span>;
  })}</span>;
});

function Label({ text }: { text: string }) {
  const ref = useRef<HTMLSpanElement>(null);
  useLayoutEffect(() => scramble(ref.current!), [text]);
  return <span ref={ref} data-anm-text-scramble="" data-anm-trigger="load"
    data-anm-charset="uppercase" data-anm-duration=".22" data-anm-stagger=".008">{text}</span>;
}

function SceneTitle({ name }: { name?: string }) {
  const title = useRef<HTMLHeadingElement>(null);
  useLayoutEffect(() => {
    if (!name || !title.current?.animate || document.hidden || reduced.matches) return;
    gsap.registerPlugin(SplitText);
    const split = SplitText.create(title.current, { type: 'words,chars', aria: 'auto', tag: 'span' });
    // Only the temporary characters animate. Revert to the original, visible
    // text even if the browser suspends its animation clock mid-reveal.
    const animations = split.chars.map((char, i) => char.animate(
      [{ opacity: 0, transform: 'translateY(.32em)' }, { opacity: 1, transform: 'none' }],
      { duration: 500, delay: 260 * i / split.chars.length, easing: 'cubic-bezier(.16,1,.3,1)', fill: 'backwards' },
    ));
    return deadline(820, () => {
      animations.forEach(animation => animation.cancel());
      split.revert();
    });
  }, [name]);
  return <h1 ref={title} className={name && name.length <= 15 ? '' : 'long-name'}>{name ?? 'Loading the space'}</h1>;
}

function stage(p: number) {
  return p < .15 ? 'FEATURES · DETECTING' : p < .45 ? 'SfM' : p < 1 ? 'GAUSSIANS · STREAMING' : 'TWIN · READY';
}

export function WalkGate(props: Props & { error: string | null; enter: () => void; touch: boolean }) {
  const { manifest, ready, error, enter, touch } = props;
  const { canvas, failed, p, points, frames, actual } = useCloud({ ...props, base: error ? null : props.base }, true);
  const plain = failed || !!error;
  const percent = Math.floor((plain ? actual : p) * 100);
  const registered = Math.round(frames * Math.min(1, Math.max(0, (p - .15) / .30)));
  const label = stage(p);
  const previousStage = p === 1 ? 'GAUSSIANS · STREAMING 100%' : p >= .45
    ? `SfM · ${format.format(frames)} / ${format.format(frames)} FRAMES REGISTERED`
    : p >= .15 ? 'FEATURES · DETECTED' : '';

  return (
    <div className={'gate walk-gate' + (plain ? '' : ' cinematic')}>
      {!plain && <>
        <div className="reconstruction" aria-hidden="true"><canvas ref={canvas} /></div>
        <div className="cloud-brand" aria-hidden="true"><span className="mark" />PLY</div>
        <div className="cloud-stats" aria-hidden="true">
          <span>POINTS <b><Digits value={points} /></b></span>
          <span>FRAMES <b>{frames ? <><Digits value={registered} />/{format.format(frames)}</> : '—'}</b></span>
          <b><Digits value={percent} />%</b>
        </div>
      </>}
      <div className="gate-inner">
        <div className="wide eyebrow"><Label text="Walkthrough" /></div>
        <SceneTitle key={manifest?.name} name={manifest?.name} />
        {manifest?.notice && <p className="gate-notice">{manifest.notice.title && <b>{manifest.notice.title}. </b>}{manifest.notice.text}</p>}
        {error ? <p className="err" role="alert">{error}. Check the scene link or try again.</p> : <>
          {!plain && <div className="cloud-log">
            <div aria-hidden="true">{previousStage}</div>
            <div><Label key={label} text={label} />
              {label === 'SfM' && ` · ${format.format(registered)} / ${format.format(frames)} FRAMES REGISTERED`}
              {label === 'GAUSSIANS · STREAMING' && ` ${percent}%`}
            </div>
          </div>}
          <div className="cloud-meter">
            <div className="bar" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent} aria-label="Loading the space">
              <i style={{ transform: `scaleX(${percent / 100})` }} />
            </div>
            {!plain && <b aria-hidden="true"><Digits value={percent} />%</b>}
          </div>
          {plain && <p className="mono status">{ready ? 'Ready' : `Streaming splats · ${percent}%`}</p>}
          <button className="btn" disabled={!ready || (!plain && p < 1)} onClick={enter}>
            {touch ? 'Tap to explore' : 'Click to explore'}
            {!plain && <svg aria-hidden="true" width="20" height="20" viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.6"><path d="M2 10h15m-6-6 6 6-6 6" /></svg>}
          </button>
        </>}
      </div>
    </div>
  );
}

// Lab and AR rehearsal keep their compact preview and their own controls.
export function Cloud(props: Props) {
  const { canvas, active, actual } = useCloud(props, false);
  return (
    <div className={'reconstruction compact' + (active ? ' online' : '')} aria-hidden="true">
      <canvas ref={canvas} />
      {active && <div className="readout">
        <Label key={stage(actual)} text={stage(actual)} />
        <b><Digits value={Math.floor(actual * 100)} />%</b>
      </div>}
    </div>
  );
}
