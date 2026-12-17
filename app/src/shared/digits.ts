// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
import { gsap } from 'gsap';

export const reduced = matchMedia('(prefers-reduced-motion: reduce)');

// Decorative text must also settle when the animation ticker is suspended.
export function deadline(ms: number, finish: () => void) {
  let settled = false;
  const timer = window.setTimeout(clear, ms);
  document.addEventListener('visibilitychange', clear);
  reduced.addEventListener('change', clear);
  function clear() {
    if (settled) return;
    settled = true;
    clearTimeout(timer);
    document.removeEventListener('visibilitychange', clear);
    reduced.removeEventListener('change', clear);
    finish();
  }
  return clear;
}

export function decode(el: HTMLElement) {
  if (document.hidden || reduced.matches || el.childElementCount || !el.textContent) return;
  const label = el.textContent;
  const copy = document.createElement('span');
  copy.ariaHidden = 'true';
  copy.className = 'cipher';
  const start = performance.now();
  function step() {
    const resolved = (performance.now() - start) / 300 * label.length;
    copy.textContent = label.replace(/[\da-z]/gi, (c, i) =>
      i < resolved ? c : 'A#X49+0'[Math.floor(Math.random() * 7)],
    );
  }
  step();
  el.append(copy);
  el.classList.add('decoding');
  const timer = window.setInterval(step, 38);
  return deadline(320, () => {
    clearInterval(timer);
    copy.remove();
    el.classList.remove('decoding');
  });
}

// React may unmount a dialog immediately. Animate an inert visual copy on exit.
export function dialogMotion(el: HTMLElement) {
  if (reduced.matches || !el.matches('.route-card,.tag-dlg,.pal,.sheet')) return;
  const enter = gsap.from(el, {
    scale: 0.94,
    opacity: 0,
    ease: 'back.out(1.6)',
    duration: 0.38,
    clearProps: 'scale,opacity,transform',
  });
  return () => {
    enter.kill();
    if (reduced.matches || !el.isConnected) return;
    const rect = el.getBoundingClientRect();
    const copy = el.cloneNode(true) as HTMLElement;
    copy.inert = true;
    copy.ariaHidden = 'true';
    copy.removeAttribute('id');
    copy.querySelectorAll('[id]').forEach((child) => child.removeAttribute('id'));
    Object.assign(copy.style, {
      position: 'fixed',
      inset: 'auto',
      left: rect.left + 'px',
      top: rect.top + 'px',
      width: rect.width + 'px',
      height: rect.height + 'px',
      transform: 'none',
      pointerEvents: 'none',
      zIndex: '33',
      overflow: 'hidden',
    });
    document.body.append(copy);
    gsap.to(copy, { opacity: 0, scale: 0.96, duration: 0.14, onComplete: () => copy.remove() });
  };
}
