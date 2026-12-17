/* Ported from Annnimate "Background Fill Button" (annnimate.com), vendored via the Atlas library. */
import { gsap } from 'gsap';
import { emit, interact, wire } from './runtime';
import './background-fill-button.css';

export function init(root: ParentNode = document) {
  return wire(root,'[data-anm-background-fill-button]:not([data-anm-background-fill-button="fill"])', (el,signal) => {
    const d = el.dataset;
    const existing = el.querySelector<HTMLElement>('[data-anm-background-fill-button="fill"]');
    const fill = existing || document.createElement('span');
    if (!existing) { fill.dataset.anmBackgroundFillButton = 'fill'; fill.ariaHidden='true'; el.append(fill); }
    const start = {yPercent:100, scale:Number(d.anmStartScale ?? .5)};
    const reset = () => { gsap.set(fill,start); };
    reset();
    interact(el,signal,active => {
      gsap.killTweensOf(fill);
      if (active) reset();
      gsap.to(fill, {
        yPercent:active ? 0 : d.anmExitDirection === 'top' ? -100 : 100,
        scale:active ? 1 : start.scale, duration:Number(d.anmDuration ?? .5),ease:d.anmEase || 'power3.inOut',
        onComplete:active ? undefined : reset
      });
      emit(el,active ? 'background-fill-enter' : 'background-fill-leave');
    });
    return () => { gsap.killTweensOf(fill); if (!existing) fill.remove(); else fill.style.removeProperty('transform'); };
  },true);
}
