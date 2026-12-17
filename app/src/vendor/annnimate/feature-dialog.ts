/* Ported from Annnimate "Feature Dialog" (annnimate.com), vendored via the Atlas library. */
import { gsap } from 'gsap';
import { wire, settle } from './runtime';
import './feature-dialog.css';

// React mounts the sheet and restores focus. Only run the opening timeline on its existing modal.
export function init(root: ParentNode = document) {
  return wire(root,'[data-anm-feature-dialog]',el => {
    if (el.hasAttribute('data-anm-detail-drawer') && matchMedia('(max-width: 600px)').matches) return;
    const modal = el.querySelector('[data-anm-fdg-modal]') || el;
    const overlay = el.querySelector('[data-anm-fdg-overlay]');
    const gradient = el.querySelector('[data-anm-fdg-gradient]');
    const duration = Number(el.dataset.anmDuration ?? .55);
    const tl = gsap.timeline({defaults:{ease:el.dataset.anmEase || 'annnimate',force3D:true}});
    if (overlay) tl.to(overlay,{'--fdg-blur':'6px',backgroundColor:'rgba(10,10,10,.2)',duration:.6*duration},0);
    tl.from(modal,{y:128,duration},0).from(modal,{opacity:0,duration:.45*duration},0);
    if (gradient) tl.from(gradient,{yPercent:30,opacity:0,duration:.9*duration},.1);
    return settle(tl,()=>tl.revert());
  });
}
