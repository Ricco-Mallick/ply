/* Ported from Annnimate "Gooey Toast" (annnimate.com), vendored via the Atlas library. */
import { gsap } from 'gsap';
import { wire, settle } from './runtime';
import './gooey-toast.css';

// Single-toast branch. The demo uses the goo filter only when multiple toasts merge.
// Ply owns dismissal and has a single live region, so no stack, twin or timer is needed.
export function init(root: ParentNode = document) {
  return wire(root,'[data-anm-gooey-toast]',el => {
    const toast = el.querySelector<HTMLElement>('[data-anm-gt-toast]') || el;
    const top = el.dataset.anmPosition?.startsWith('top');
    const rect = toast.getBoundingClientRect();
    const inset = top ? rect.top : innerHeight-rect.bottom;
    const tl = gsap.timeline().from(toast,{
      y:(top ? -1 : 1)*(Math.ceil(rect.height)+inset+12),duration:Number(el.dataset.anmDuration ?? .45),
      ease:'annnimate',force3D:true
    },.01);
    return settle(tl,()=>tl.revert());
  });
}
