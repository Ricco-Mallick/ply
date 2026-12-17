/* Ported from Annnimate "Multi-Step Form" (annnimate.com), vendored via the Atlas library. */
import { gsap } from 'gsap';
import { wire, settle } from './runtime';
import './multi-step-form.css';

// The capture tutorial mounts one step at a time. Keep navigation and validation with the app.
export function init(root: ParentNode = document) {
  return wire(root,'[data-anm-multi-step-form]',el => {
    const step = el.querySelector('[data-anm-mstf-step]') || el;
    const fields = step.querySelectorAll('[data-anm-mstf-reveal]');
    const face = step.querySelector('[data-anm-mstf-counter-face-next]');
    const direction = el.dataset.anmDirection === 'back' ? -1 : 1;
    const duration = Number(el.dataset.anmDuration ?? .3);
    const tl = gsap.timeline({defaults:{ease:el.dataset.anmEase || 'annnimateInOut',force3D:true}});
    tl.from(step,{x:direction*40,opacity:0,duration},0);
    if (face) tl.from(face,{yPercent:direction*100,duration:.6*duration},0);
    if (fields.length) tl.from(fields,{yPercent:100,opacity:0,ease:'annnimate',duration:.85*duration},.35*duration);
    return settle(tl,()=>tl.revert());
  });
}
