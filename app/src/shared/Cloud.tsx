// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
import { useEffect, useImperativeHandle, useRef, useState, type Ref } from 'react';
import { gsap } from 'gsap';
import type { SceneManifest } from '../walk/scene';
import { drawRoom, sampleRoom } from './pointcloud-loader';
import { decode, reduced, roll } from './digits';
import './cloud.css';

export type Exit = (done: () => void) => void;

export function Cloud({
  manifest,
  base,
  progress,
  ready = false,
  exit,
}: {
  manifest: SceneManifest;
  base: URL;
  progress: number;
  ready?: boolean;
  exit?: Ref<Exit>;
}) {
  const canvas = useRef<HTMLCanvasElement>(null),
    label = useRef<HTMLSpanElement>(null),
    number = useRef<HTMLSpanElement>(null);
  const state = useRef<{ progress: number; burst: number; refresh?: () => void }>({ progress: 0, burst: 0 });
  const [active, setActive] = useState(false);
  const [still, setStill] = useState(reduced.matches);
  const timeline = useRef<gsap.core.Timeline | null>(null);
  const p = ready ? 1 : Math.max(0, Math.min(progress, 1));
  const frames = manifest.cameraPath?.length ?? 0;
  const stage = ready
    ? 'TWIN · READY'
    : p < 0.08
      ? 'FEATURES · MATCHING'
      : p < 0.55 && frames
        ? 'SfM'
        : 'GAUSSIANS · STREAMING';
  useEffect(() => {
    const change = () => {
      setStill(reduced.matches);
      timeline.current?.progress(1);
    };
    reduced.addEventListener('change', change);
    return () => {
      reduced.removeEventListener('change', change);
      timeline.current?.kill();
    };
  }, []);
  useEffect(() => {
    const controller = new AbortController();
    let dispose: (() => void) | undefined;
    const fail = () => {
      dispose?.();
      dispose = undefined;
      setActive(false);
      timeline.current?.progress(1);
    };
    const count = still
      ? 16000
      : !exit || navigator.hardwareConcurrency <= 4 || matchMedia('(pointer: coarse)').matches
        ? 40000
        : 96000;
    sampleRoom(manifest, base, count, controller.signal)
      .then((room) => {
        if (controller.signal.aborted) return;
        dispose = drawRoom(canvas.current!, room, manifest.cameraPath ?? [], state.current, still, fail);
        setActive(true);
      })
      .catch(() => {
        if (!controller.signal.aborted) fail();
      });
    return () => {
      controller.abort();
      dispose?.();
    };
  }, [manifest, base, still, exit]);
  useEffect(() => {
    state.current.progress = p;
    state.current.refresh?.();
  }, [p]);
  const percent = Math.round(p * 100);
  useEffect(() => {
    if (!active) return;
    const tween = roll(number.current!, percent);
    return () => {
      tween?.kill();
    };
  }, [active, percent, still]);
  useEffect(() => {
    if (!active) return;
    const tween = decode(label.current!);
    return () => {
      tween?.kill();
    };
  }, [stage, active, still]);
  useImperativeHandle(
    exit,
    () => (done) => {
      if (!active || still) return done();
      if (timeline.current) return;
      const gate = canvas.current!.closest('.gate')!;
      timeline.current = gsap
        .timeline({ onComplete: done })
        .to(gate.querySelector('.gate-inner'), { opacity: 0, y: 15, duration: 0.32 })
        .to(state.current, { burst: 1, duration: 1.15, ease: 'power2.in' }, 0)
        .to(canvas.current, { filter: 'brightness(2.6)', duration: 0.3, yoyo: true, repeat: 1 }, 0.26)
        .to(gate, { autoAlpha: 0, duration: 0.46 }, 0.7);
    },
    [active, still],
  );
  return (
    <div className={'reconstruction' + (active ? ' online' : '')} aria-hidden="true">
      <canvas ref={canvas} />
      {active && (
        <div className="readout">
          <span key={stage} ref={label}>
            {stage}
          </span>
          {stage === 'SfM' && (
            <>
              {' '}
              · {Math.floor(p * frames)}/{frames} FRAMES REGISTERED
            </>
          )}
          <b>
            <span ref={number} /> %
          </b>
        </div>
      )}
    </div>
  );
}
