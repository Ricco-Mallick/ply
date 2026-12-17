/* Ported from Annnimate "Icon Button" (annnimate.com), vendored via the Atlas library. */
import { gsap } from 'gsap';
import { wire, interact, emit } from './runtime';
import './icon-button.css';

export function init(root: ParentNode = document) {
  return wire(root,'[data-anm-icon-button]',(el,signal) => {
    const icon = el.querySelector<HTMLElement>('[data-anm-icon-button-icon]');
    if (!icon) return;
    const bg = el.querySelector('[data-anm-icon-button-bg]');
    const copy = icon.cloneNode(true) as HTMLElement;
    copy.ariaHidden = 'true';
    Object.assign(copy.style,{position:'absolute',inset:'0'});
    icon.after(copy);
    const d = el.dataset;
    const tl = gsap.timeline({paused:true,defaults:{ease:d.anmEase || 'power3.inOut',
      duration:Number(d.anmDuration ?? .5),delay:Number(d.anmDelay || 0)}});
    gsap.set(copy,{xPercent:-100,yPercent:100});
    tl.to(icon,{xPercent:100,yPercent:-100},0).to(copy,{xPercent:0,yPercent:0},0);
    if (d.anmColor) tl.to(el,{color:d.anmColor},0);
    if (bg) tl.to(bg,{scaleX:10,scaleY:5},0);
    interact(el,signal,active => {
      if (active) tl.play(); else tl.reverse();
      emit(el,active ? 'icon-button-enter' : 'icon-button-leave');
    });
    return () => { tl.revert(); copy.remove(); };
  },true);
}
