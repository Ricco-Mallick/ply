/* Ported from Annnimate "Process List" (annnimate.com), vendored via the Atlas library. */
import { gsap } from 'gsap';
import { wire } from './runtime';
import './process-list.css';

// The guide already chooses the current SOP section. Drive the demo rail from aria-current.
export function init(root: ParentNode = document) {
  return wire(root,'[data-anm-process-list]',el => {
    const rail = el.querySelector<HTMLElement>('[data-anm-pls-rail]');
    const segment = el.querySelector<HTMLElement>('[data-anm-pls-seg]');
    const steps = [...el.querySelectorAll<HTMLElement>('[data-anm-pls-step]')];
    if (!rail || !segment || !steps.length) return;
    const edges = {top:0,bottom:0};
    const y = gsap.quickSetter(segment,'y','px'), scale = gsap.quickSetter(segment,'scaleY');
    let last = 0, height = 1, tl: gsap.core.Timeline | undefined;
    const paint = () => { y(edges.top); scale(Math.max(0,edges.bottom-edges.top)/height); };
    function move(snap=false) {
      const step = steps.find(item=>item.querySelector('[aria-current="step"]')) || steps[0];
      const target = {top:step.offsetTop,bottom:step.offsetTop+step.offsetHeight};
      height = rail!.offsetHeight || 1;
      tl?.kill();
      if (snap) { Object.assign(edges,target); paint(); return; }
      const down = target.top >= edges.top;
      const head = down ? 'bottom' : 'top', tail = down ? 'top' : 'bottom';
      const fast = performance.now()-last < Number(el.dataset.anmDuration ?? .8)*1000;
      last = performance.now();
      const ease = fast ? 'annnimate' : el.dataset.anmEase || 'annnimateInOut';
      tl = gsap.timeline({onUpdate:paint})
        .to(edges,{[head]:target[head],duration:.4,ease},0)
        .to(edges,{[tail]:target[tail],duration:.48,ease},fast ? 0 : .08);
    }
    const selection = new MutationObserver(()=>move());
    selection.observe(el,{attributes:true,subtree:true,attributeFilter:['aria-current']});
    const resize = new ResizeObserver(()=>move(true));
    resize.observe(rail);
    move(true);
    return () => { selection.disconnect(); resize.disconnect(); tl?.kill(); segment.style.removeProperty('transform'); };
  });
}
