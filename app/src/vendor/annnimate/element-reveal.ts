/* Ported from Annnimate "Element Reveal" (annnimate.com), vendored via the Atlas library. */
import { gsap } from 'gsap';
import { wire, enter, settle } from './runtime';
import './element-reveal.css';

export function init(root: ParentNode = document) {
  return wire(root,'[data-anm-scroll-reveal]',el => enter(el,() => {
    const d = el.dataset, distance = Number(d.anmDistance ?? 50);
    const from: gsap.TweenVars = {opacity:0};
    switch(d.anmType || d.anmScrollReveal) {
      case 'slide': case 'slide-up': from.y=distance; break;
      case 'slide-down': from.y=-distance; break;
      case 'slide-left': from.x=distance; break;
      case 'slide-right': from.x=-distance; break;
      case 'scale': from.scale=Number(d.anmScale ?? .9); break;
      case 'blur': from.filter='blur('+(d.anmBlur ?? 10)+'px)'; break;
      case 'rotate': from.rotation=Number(d.anmRotate ?? 10); break;
      case 'clip': from.clipPath='polygon(0% 0%,100% 0%,100% 0%,0% 0%)'; break;
      case 'clip-center': from.clipPath='polygon(50% 50%,50% 50%,50% 50%,50% 50%)'; break;
    }
    const targets = el.querySelectorAll(d.anmTarget || ':scope > *');
    // Respect existing card/disabled opacity and inline transforms on cleanup.
    const tween = gsap.from(targets.length ? targets : el, {...from,force3D:true,
      duration:Number(d.anmDuration ?? .8),ease:d.anmEase || 'expo.out',stagger:Number(d.anmStagger || 0)});
    return settle(tween,() => tween.revert());
  },'top 96%'));
}
