/* Ported from Annnimate "Detail Drawer" (annnimate.com), vendored via the Atlas library. */
import { gsap } from 'gsap';
import { wire, settle, emit } from './runtime';
import './detail-drawer.css';

export function init(root: ParentNode = document) {
  return wire(root,'[data-anm-detail-drawer]',el => {
    if (el.hasAttribute('data-anm-feature-dialog') && !matchMedia('(max-width: 600px)').matches) return;
    const panel = el.querySelector('[data-anm-dd-panel]') || el;
    const fade = panel.querySelectorAll('[data-anm-dd-reveal-fade]');
    const left = el.dataset.anmDdDirection === 'left';
    const clip = left ? '--dd-clip-r' : '--dd-clip-l';
    const duration = Number(el.dataset.anmDuration ?? .7);
    const tl = gsap.timeline({defaults:{ease:el.dataset.anmEase || 'expo.out',duration,force3D:true}});
    tl.from(panel,{xPercent:left ? -100 : 100},0).fromTo(panel,{[clip]:'100%'},{[clip]:'0%'},.1);
    if (fade.length) tl.from(fade,{opacity:0,duration:.6,ease:'expo.out',stagger:.12},.3*duration+.29);
    emit(el,'dd-open',{container:el});
    return settle(tl,()=>tl.revert());
  });
}
