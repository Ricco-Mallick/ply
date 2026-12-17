/* Ported from Annnimate "Magnetic Button" (annnimate.com), vendored via the Atlas library. */
import { gsap } from 'gsap';
import { wire } from './runtime';
import './magnetic-button.css';

export function init(root: ParentNode = document) {
  return wire(root,'[data-anm-magnetic-button]',(el,signal) => {
    const d = el.dataset;
    const targets = [el];
    const text = el.querySelector<HTMLElement>('[data-anm-magnetic-text]');
    if (text && d.anmTextMagnet !== 'false') targets.push(text);
    const release = () => targets.forEach((target,i) => {
      gsap.to(target,{x:0,y:0,ease:d.anmReleaseEase || 'elastic.out(1, 0.3)',
        duration:Number(d.anmReleaseDuration ?? 1.6)*(i ? 1.25 : 1), overwrite:true,clearProps:'transform'});
    });
    el.addEventListener('pointermove',e => {
      if (e.pointerType === 'touch' || el.matches(':disabled')) return;
      const rect = el.getBoundingClientRect();
      targets.forEach((target,i) => {
        const scale = Number(i ? d.anmTextStrength ?? 35 : d.anmStrength ?? 25)/16;
        gsap.to(target,{x:((e.clientX-rect.left)/el.offsetWidth-.5)*scale+'em',
          y:((e.clientY-rect.top)/el.offsetHeight-.5)*scale+'em', rotate:'.001deg',
          duration:Number(d.anmDuration ?? 1)*(i ? 1.25 : 1),ease:d.anmEase || 'power4.out',overwrite:true});
      });
    },{signal});
    el.addEventListener('pointerleave',release,{signal});
    el.addEventListener('pointercancel',release,{signal});
    return () => { gsap.killTweensOf(targets); gsap.set(targets,{clearProps:'transform'}); };
  },true);
}
