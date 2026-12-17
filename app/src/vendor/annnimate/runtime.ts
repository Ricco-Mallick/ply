// Shared lifecycle for the Atlas Annnimate ports. Never kill other components' GSAP work.
import { gsap } from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import { CustomEase } from 'gsap/CustomEase';
import './runtime.css';

gsap.registerPlugin(CustomEase);
CustomEase.create('annnimate', 'M0,0 C0.3,0.9 0.1,1 1,1');
CustomEase.create('annnimateInOut', 'M0,0 C0.7,0 0.16,1 1,1');

export type Cleanup = () => void;
type Host = HTMLElement | SVGElement;
const devices: Record<string,string> = {
  mobile: '(max-width: 479px)', tablet: '(max-width: 991px)',
  landscape: '(orientation: landscape) and (max-width: 767px)', desktop: '(min-width: 992px)',
};

export function wire<T extends Host = HTMLElement>(root: ParentNode, selector: string,
    install: (el: T, signal: AbortSignal) => Cleanup | void, pointer = false): Cleanup {
  const nodes = [...root.querySelectorAll<T>(selector)];
  if (root instanceof Element && root.matches(selector)) nodes.unshift(root as T);
  if (!nodes.length) return () => {};
  const media = matchMedia('(prefers-reduced-motion: no-preference)' + (pointer ? ' and (hover:hover) and (pointer:fine)' : ''));
  let listeners: AbortController;
  const cleanups: Cleanup[] = [];
  function clear() {
    listeners?.abort();
    for (const dispose of cleanups.splice(0).reverse()) dispose();
  }
  function mount() {
    clear();
    if (!media.matches) return;
    listeners = new AbortController();
    for (const el of nodes) {
      if (el.dataset.anmDisable?.split(',').some(k => devices[k.trim()] && matchMedia(devices[k.trim()]).matches)) continue;
      const dispose = install(el, listeners.signal);
      if (dispose) cleanups.push(dispose);
    }
  }
  mount();
  media.addEventListener('change', mount);
  return () => { media.removeEventListener('change', mount); clear(); };
}

export function emit(el: Element, event: string, detail = {}) {
  el.dispatchEvent(new CustomEvent('anm-' + event, { detail: { element: el, ...detail } }));
}

// Create the starting state only on entry. Never leave unread content hidden below the fold.
export function enter(el: Host, play: () => Cleanup | void, start = 'top 80%'): Cleanup {
  let stop: Cleanup | void;
  let trigger: ScrollTrigger | undefined;
  const run = () => { if (!document.hidden) stop = play(); };
  if (el.dataset.anmTrigger === 'load' || el.closest('[data-motion="walk"],[data-motion="model"],[data-motion="lab"]')) run();
  else {
    gsap.registerPlugin(ScrollTrigger);
    trigger = ScrollTrigger.create({ trigger: el, start: 'clamp('+(el.dataset.anmStart || start)+')',
      once: true, invalidateOnRefresh: true, onEnter: run });
  }
  return () => { trigger?.kill(); stop?.(); };
}

export function interact(el: HTMLElement, signal: AbortSignal, change: (active: boolean, ev?: PointerEvent) => void) {
  let over = false, focused = false;
  el.addEventListener('pointerenter', e => {
    if (e.pointerType === 'touch' || el.matches(':disabled')) return;
    over = true; change(true, e);
  }, { signal });
  const leave = (e: PointerEvent) => { if (over && !focused) change(false, e); over = false; };
  el.addEventListener('pointerleave', leave, { signal });
  el.addEventListener('pointercancel', leave, { signal });
  el.addEventListener('focusin', () => {
    focused = el.matches(':focus-visible') || !!el.querySelector(':focus-visible');
    if (focused && !over) change(true);
  }, { signal });
  el.addEventListener('focusout', () => { if (focused && !over) change(false); focused = false; }, { signal });
}

// Keep React's text nodes, accessible name and line boxes in place. Animate only a decorative layer.
export function layer(el: HTMLElement) {
  const copy = document.createElement('span');
  copy.ariaHidden = 'true';
  copy.className = 'anm-layer';
  el.append(copy);
  el.classList.add('anm-layered');
  return { copy, remove() { copy.remove(); el.classList.remove('anm-layered'); } };
}

export function settle(animation: gsap.core.Animation, finish: Cleanup) {
  let done = false;
  function stop() {
    if (done) return;
    done = true;
    document.removeEventListener('visibilitychange', stop);
    animation.kill();
    finish();
  }
  document.addEventListener('visibilitychange', stop);
  animation.eventCallback('onComplete', stop);
  return stop;
}

export function textTriggers(el: HTMLElement, signal: AbortSignal, play: () => Cleanup | void) {
  const d = el.dataset;
  let stop: Cleanup | void, entered = false;
  const run = () => {
    if (document.hidden || (entered && d.anmOnce === 'true')) return;
    stop?.();
    stop = play();
    entered = true;
  };
  const triggers = (d.anmTrigger || 'scroll').split(',').map(t => t.trim());
  const target = d.anmTriggerElement ? document.querySelector(d.anmTriggerElement) : el;
  if (triggers.includes('hover') && matchMedia('(hover:hover) and (pointer:fine)').matches) {
    target?.addEventListener('pointerenter', e => { if ((e as PointerEvent).pointerType !== 'touch') run(); }, { signal });
  }
  if (triggers.includes('click')) target?.addEventListener('click', run, { signal });
  if (triggers.includes('load')) run();
  const scroll = triggers.includes('scroll') ? enter(el, run) : undefined;
  return () => { scroll?.(); stop?.(); };
}
