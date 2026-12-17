/* Ported from Annnimate "Circle Fill Button" (annnimate.com), vendored via the Atlas library. */
import { gsap } from 'gsap';
import { interact, wire, emit } from './runtime';
import './circle-fill-button.css';

export function init(root: ParentNode = document) {
  return wire(root,'[data-anm-circle-fill-button]',(el,signal) => {
    const existing = el.querySelector<HTMLElement>('[data-anm-circle-fill-button-circle]');
    const circle = existing || document.createElement('span');
    if (!existing) { circle.dataset.anmCircleFillButtonCircle=''; circle.ariaHidden='true'; el.append(circle); }
    const d = el.dataset;
    gsap.set(circle,{scale:0,xPercent:-50,yPercent:-50});
    interact(el, signal, (active,event) => {
      const rect = el.getBoundingClientRect();
      const left = event ? event.clientX-rect.left : rect.width/2, top = event ? event.clientY-rect.top : rect.height/2;
      const radius = Math.hypot(Math.max(left,rect.width-left),Math.max(top,rect.height-top));
      gsap.killTweensOf(circle);
      gsap.set(circle,{left,top,xPercent:-50,yPercent:-50});
      gsap.to(circle,{scale:active ? 2*radius/parseFloat(getComputedStyle(circle).width) : 0,
        duration:Number(d.anmDuration ?? .8),ease:d.anmEase || 'expo.out',delay:active ? Number(d.anmDelay || 0) : 0});
      emit(el,active ? 'circle-fill-enter' : 'circle-fill-leave');
    });
    return () => { gsap.killTweensOf(circle); if (!existing) circle.remove(); else gsap.set(circle,{clearProps:'transform,left,top'}); };
  },true);
}
