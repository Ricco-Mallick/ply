/* Ported from Annnimate "Gradient Footer" (annnimate.com), vendored via the Atlas library. */
import { gsap } from 'gsap';
import { SplitText } from 'gsap/SplitText';
import { wire, enter, settle } from './runtime';
import './gradient-footer.css';

export function init(root: ParentNode = document) {
  return wire(root,'[data-anm-gradient-footer]',el => enter(el,()=>{
    const glow = el.querySelector('[data-anm-gf-glow]');
    const word = el.querySelector<HTMLElement>('[data-anm-gf-wordmark] [data-anm-gf-word]');
    el.style.setProperty('--gf-arch',(el.dataset.anmArch || '95')+'%');
    const tl = gsap.timeline();
    if (glow) tl.fromTo(glow,{opacity:0},{opacity:1,duration:2*Number(el.dataset.anmDuration ?? 1.4),ease:'power3.out'},.25);
    const split = word && SplitText.create(word,{type:'chars',charsClass:'gf_wm_char',tag:'span',aria:'auto'});
    if (split) tl.fromTo(split.chars,{yPercent:110},{yPercent:0,duration:.9,ease:'expo.out',stagger:.05},.1);
    return settle(tl,()=>{ tl.revert(); split?.revert(); el.style.removeProperty('--gf-arch'); });
  },'top 88%'));
}
