// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
import { gsap } from 'gsap';

export const reduced = matchMedia('(prefers-reduced-motion: reduce)');

export function decode(el: HTMLElement) {
  if (reduced.matches || el.childElementCount || !el.textContent) return;
  const label = el.textContent;
  const copy = document.createElement('span');
  copy.ariaHidden = 'true';
  copy.className = 'cipher';
  el.append(copy);
  el.classList.add('decoding');
  const step = { value: 0 };
  const clear = () => {
    copy.remove();
    el.classList.remove('decoding');
  };
  return gsap.to(step, {
    value: label.length,
    duration: 0.55,
    ease: 'none',
    onUpdate() {
      copy.textContent = label.replace(/[\da-z]/gi, (c, i) =>
        i < step.value ? c : 'A#X49+0'[Math.floor(Math.random() * 7)],
      );
    },
    onComplete: clear,
    onInterrupt: clear,
  });
}

export function roll(el: HTMLElement, target: number) {
  const from = Number(el.dataset.value ?? 0);
  el.dataset.value = String(target);
  el.textContent = String(target);
  if (reduced.matches || target === from) return;
  const reel = document.createElement('span');
  reel.className = 'percent-reel';
  reel.ariaHidden = 'true';
  const steps = Math.min(10, Math.abs(target - from));
  reel.textContent = Array.from({ length: steps + 1 }, (_, i) => Math.round(from + ((target - from) * i) / steps)).join(
    '\n',
  );
  el.append(reel);
  el.classList.add('rolling');
  const clear = () => {
    reel.remove();
    el.classList.remove('rolling');
  };
  return gsap.to(reel, { y: -steps + 'em', duration: 0.32, ease: 'power2.out', onComplete: clear, onInterrupt: clear });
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
