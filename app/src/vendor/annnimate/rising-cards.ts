/* Ported from Annnimate "Rising Cards" (annnimate.com), vendored via the Atlas library. */
import { gsap } from 'gsap';
import { wire, enter, settle } from './runtime';
import './rising-cards.css';

export function init(root: ParentNode = document) {
  return wire(root,'[data-anm-rising-cards]',el => {
    const stage = el.querySelector<HTMLElement>('[data-anm-rcd-stage]');
    if (!stage) return;
    const duration = Number(el.dataset.anmDuration ?? .9);
    const stops = [...stage.querySelectorAll<HTMLElement>('[data-anm-rcd-card]')].map(card => enter(card,() => {
      const inner = card.querySelector('[data-anm-rcd-inner]') || card;
      const img = card.querySelector('[data-anm-rcd-img]');
      const tl = gsap.timeline({defaults:{ease:'annnimate',duration,force3D:true}});
      tl.fromTo(inner,{'--rcd-clip-top':'100%','--rcd-clip-side':'22%'},{'--rcd-clip-top':'0%','--rcd-clip-side':'0%'},0)
        .fromTo(inner,{y:.12*stage.offsetHeight},{y:0},0)
        .fromTo(inner,{scale:Number(el.dataset.anmScaleFrom ?? .88)},{scale:1},0);
      if (img) tl.fromTo(img,{scale:1.12},{scale:1,duration:1.3*duration},0);
      return settle(tl,() => tl.revert());
    },'bottom bottom-='+Math.round(.04*stage.offsetHeight)));
    return () => stops.forEach(stop=>stop());
  });
}
