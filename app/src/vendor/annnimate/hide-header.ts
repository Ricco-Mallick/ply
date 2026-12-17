/* Ported from Annnimate "Hide Header" (annnimate.com), vendored via the Atlas library. */
import { gsap } from 'gsap';
import { ScrollTrigger } from 'gsap/ScrollTrigger';
import { wire, emit } from './runtime';
import './hide-header.css';

export function init(root: ParentNode = document) {
  return wire(root,'[data-anm-hide-header]',(el,signal) => {
    gsap.registerPlugin(ScrollTrigger);
    const d = el.dataset;
    const value = d.anmHideHeader || d.anmHideThreshold || '100';
    const threshold = () => parseFloat(value)*(value.includes('vh') ? innerHeight/100 :
      value.includes('%') ? document.documentElement.scrollHeight/100 : 1);
    const ease = d.anmHideEase || 'cubic-bezier(0.34,1.56,0.64,1)';
    const transition = (d.anmHideDuration || '.4')+'s '+ease;
    el.style.transition = d.anmHideVariation === 'instant' ? 'none' : 'transform '+transition+',scale '+transition;
    function toggle(hidden:boolean) {
      if (hidden && el.matches(':focus-within')) return;
      if (el.classList.contains('is-hidden') === hidden) return;
      el.classList.toggle('is-hidden',hidden);
      emit(el,hidden ? 'hide-header-hidden' : 'hide-header-visible',{header:el});
    }
    el.addEventListener('focusin',()=>toggle(false),{signal});
    const trigger = ScrollTrigger.create(d.anmHideTrigger ? {
      trigger:d.anmHideTrigger,start:'top 80%',onEnter:()=>toggle(true),onLeaveBack:()=>toggle(false)
    } : {
      start:()=>threshold(),end:'max',onUpdate:self=>toggle(self.direction===1 && self.progress>0)
    });
    return () => { trigger.kill(); el.style.removeProperty('transition'); el.classList.remove('is-hidden'); };
  });
}
