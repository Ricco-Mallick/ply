// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
import { gsap } from 'gsap';
import { SplitText } from 'gsap/SplitText';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import { decode, reduced } from './digits';
import './motion.css';

const desktop = matchMedia('(hover:hover) and (pointer:fine)');
const seen = new WeakSet<Element>();
const page = document.body.dataset.motion;
const viewer = ['walk', 'lab', 'model'].includes(page ?? '');

function headline(el: HTMLElement) {
  const split = SplitText.create(el, { type: 'words,chars', aria: 'auto', tag: 'span' });
  gsap.from(split.chars, {
    opacity: 0,
    yPercent: 52,
    filter: 'blur(7px)',
    duration: 0.63,
    stagger: { amount: 0.42 },
    ease: 'power3.out',
    onComplete: () => split.revert(),
  });
}

// Leave the real, formatted number in flow. Only the decorative digit strips move.
function counter(el: HTMLElement) {
  if (reduced.matches || !el.isConnected) return;
  const strips: HTMLElement[] = [];
  const overlay = document.createElement('span');
  overlay.ariaHidden = 'true';
  overlay.className = 'reels';
  for (const c of el.textContent ?? '') {
    if (!/\d/.test(c)) {
      overlay.append(c);
      continue;
    }
    const strip = document.createElement('span');
    strip.textContent = Array.from({ length: 11 }, (_, i) => (Number(c) + i) % 10).join('\n');
    overlay.append(strip);
    strips.push(strip);
  }
  el.classList.add('rolling');
  el.append(overlay);
  gsap.to(strips, {
    y: '-10em',
    duration: 1,
    ease: 'power3.out',
    stagger: 0.045,
    onComplete() {
      overlay.remove();
      el.classList.remove('rolling');
    },
  });
}

function pointer(el: HTMLElement, tilt: boolean) {
  if (!desktop.matches) return;
  const move = (e: PointerEvent) => {
    if (reduced.matches || e.pointerType === 'touch') return;
    const r = el.getBoundingClientRect(),
      x = e.clientX - r.left,
      y = e.clientY - r.top;
    el.style.setProperty('--mx', x + 'px');
    el.style.setProperty('--my', y + 'px');
    const dx = x / r.width - 0.5,
      dy = y / r.height - 0.5;
    if (tilt)
      gsap.to(el, {
        rotationX: -dy * 7,
        rotationY: dx * 7,
        transformPerspective: 800,
        overwrite: 'auto',
        duration: 0.25,
      });
    else if (!el.matches('.ghost,.cta-ghost')) gsap.to(el, { x: dx * 9, y: dy * 7, overwrite: 'auto', duration: 0.25 });
  };
  el.classList.add(tilt ? 'sheen' : 'flood');
  el.addEventListener('pointerenter', move);
  if (!el.matches('.ghost,.cta-ghost')) {
    el.addEventListener('pointermove', move);
    el.addEventListener(
      'pointerleave',
      () =>
        !reduced.matches &&
        gsap.to(el, {
          rotationX: 0,
          rotationY: 0,
          x: 0,
          y: 0,
          duration: 0.45,
          ease: 'back.out(2)',
          overwrite: 'auto',
          clearProps: 'transform',
        }),
    );
  }
}

function divider(el: HTMLElement) {
  if (!desktop.matches) return;
  const rail = document.createElement('div');
  rail.ariaHidden = 'true';
  rail.className = 'elastic';
  rail.innerHTML = '<svg viewBox="0 0 100 24" preserveAspectRatio="none"><path d="M0 12 Q50 12 100 12"/></svg>';
  el.append(rail);
  const path = rail.querySelector('path')!;
  const bend = { y: 12 };
  rail.addEventListener('pointerenter', (e) => {
    if (reduced.matches) return;
    const x = (100 * e.offsetX) / rail.clientWidth;
    bend.y = e.offsetY < 12 ? 34 : -10;
    gsap.to(bend, {
      y: 12,
      duration: 0.95,
      overwrite: true,
      ease: 'elastic.out(1,.28)',
      onUpdate() {
        path.setAttribute('d', `M0 12 Q${x} ${bend.y} 100 12`);
      },
    });
  });
}

function cursor() {
  if (!desktop.matches) return;
  const dot = document.createElement('div'),
    ring = document.createElement('div');
  dot.className = 'ply-dot';
  ring.className = 'ply-ring';
  document.body.append(dot, ring);
  const hide = () => {
    dot.hidden = ring.hidden = true;
  };
  hide();
  document.addEventListener('pointermove', (e) => {
    const target = e.target as Element;
    if (
      reduced.matches ||
      e.pointerType === 'touch' ||
      target.closest('canvas,video,.an-ui.live,input,textarea,iframe')
    )
      return hide();
    dot.hidden = ring.hidden = false;
    gsap.set(dot, { x: e.clientX, y: e.clientY });
    gsap.to(ring, {
      x: e.clientX,
      y: e.clientY,
      scale: target.closest('a,button,label') ? 1.7 : 1,
      duration: 0.28,
      overwrite: true,
    });
  });
  document.documentElement.addEventListener('pointerleave', hide);
  window.addEventListener('blur', hide);
}

function transitions() {
  // Cross-document navigations have a native snapshot lifecycle. Keep native link behaviour.
  window.addEventListener('pagereveal', () => {
    try {
      const key = 'ply-origin',
        raw = sessionStorage.getItem(key);
      sessionStorage.removeItem(key);
      if (!raw) return;
      const { href, x, y } = JSON.parse(raw);
      if (href === location.href) originAt(x, y);
    } catch {
      /* storage may be disabled */
    }
  });
  function originAt(x: number, y: number) {
    document.documentElement.style.setProperty('--origin', x + 'px ' + y + 'px');
  }
  document.addEventListener('click', (e) => {
    if (reduced.matches || e.defaultPrevented || e.button || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
    const a = (e.target as Element).closest<HTMLAnchorElement>('a[href]');
    if (!a || a.target || a.hasAttribute('download') || a.origin !== location.origin) return;
    const x = e.detail ? e.clientX : innerWidth / 2,
      y = e.detail ? e.clientY : innerHeight / 2;
    if (a.pathname === location.pathname && a.search === location.search && a.hash && document.startViewTransition) {
      originAt(x, y);
      e.preventDefault();
      document.startViewTransition(() => {
        location.hash = a.hash;
      });
    } else {
      try {
        sessionStorage.setItem('ply-origin', JSON.stringify({ href: a.href, x, y }));
      } catch {
        /* native fallback */
      }
    }
  });
}

// WalkGate owns its reveal, counters and exit, including cleanup on unmount.
const heading = viewer ? '.gate:not(.gone,.walk-gate) h1,[data-heading]' : page === 'capture' ? '.start-hero h1' : 'h1';
const eyebrow = viewer ? '.gate:not(.gone,.walk-gate) .eyebrow' : '.eyebrow,.toc-h,.an-brand,.sec.mono';
const buttons = viewer ? '.gate:not(.walk-gate) .btn,.route-card .btn,.tag-dlg .btn,#place-go' : '.btn,.ghost,.cta-ghost,.cta .primary';
const cards = '#demos .card,.an-mode';
const reveal = '.cards .card,.choices .choice,.prose > :is(h2,h3,table,ul,ol,blockquote),.grid .card';
const hooks = [
  heading,
  eyebrow,
  buttons,
  '[data-counter]',
  ...(viewer ? [] : [cards, reveal, '[data-divider]', '[data-floating]']),
].join(',');

function setup(el: HTMLElement) {
  if (seen.has(el) || el.closest('[inert],.an-ui.live') || reduced.matches) return;
  seen.add(el);
  if (el.matches(heading)) headline(el);
  if (el.matches(eyebrow)) {
    decode(el);
    if (!viewer) el.addEventListener('pointerenter', () => decode(el));
  }
  if (el.matches(buttons)) pointer(el, false);
  if (el.matches('[data-counter]')) {
    if (viewer) counter(el);
    else ScrollTrigger.create({ trigger: el, start: 'top 97%', once: true, onEnter: () => counter(el) });
  }
  if (viewer) return;
  if (el.matches(cards)) pointer(el, true);
  if (el.matches('[data-divider]')) divider(el);
  if (el.matches('[data-floating]')) {
    const scroll = () => el.classList.toggle('floated', scrollY > 48);
    scroll();
    window.addEventListener('scroll', scroll, { passive: true });
  }
  if (el.matches(reveal)) {
    ScrollTrigger.create({
      trigger: el,
      start: 'top 98%',
      once: true,
      onEnter() {
        if (!reduced.matches)
          gsap.from(el, {
            opacity: 0,
            y: 18,
            duration: 0.65,
            ease: 'power3.out',
            delay: el.matches('.card,.choice') ? (Array.from(el.parentElement!.children).indexOf(el) % 4) * 0.075 : 0,
            clearProps: 'opacity,transform',
          });
      },
    });
  }
}

function scan(root: Element) {
  // Ignore additions inside live projection layers and frequently changing readouts.
  if (viewer && root.closest('.lab-labels,.reconstruction,#outliner-list')) return;
  if (root instanceof HTMLElement && root.matches(hooks)) setup(root);
  root.querySelectorAll<HTMLElement>(hooks).forEach(setup);
}

if (!reduced.matches) {
  document.documentElement.classList.add('js-motion');
  gsap.registerPlugin(SplitText);
  if (!viewer) {
    gsap.registerPlugin(ScrollTrigger);
    cursor();
  }
  transitions();
  scan(document.body);
  reduced.addEventListener('change', () => {
    if (!reduced.matches) return;
    document.querySelectorAll<HTMLElement>('.sheen,.flood').forEach((el) => {
      gsap.killTweensOf(el);
      el.style.removeProperty('transform');
    });
  });
  const watcher = new MutationObserver((records) => {
    for (const record of records)
      for (const node of record.addedNodes)
        if (node instanceof HTMLElement && node.isConnected && !node.closest('svg,[inert]')) scan(node);
  });
  watcher.observe(document.body, { childList: true, subtree: true });
}
