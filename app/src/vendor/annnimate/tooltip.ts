/* Ported from Annnimate "Tooltip" (annnimate.com), vendored via the Atlas library. */
import { gsap } from 'gsap';
import { Flip } from 'gsap/Flip';
import { interact, wire, emit } from './runtime';
import './tooltip.css';

gsap.registerPlugin(Flip);
export function init(root: ParentNode = document) {
  return wire(root,'[data-anm-tooltip]',(el,signal) => {
    const d = el.dataset, offset = Number(d.anmOffset ?? 8);
    const tip = document.createElement('div');
    tip.className='tooltip_wrap';
    tip.ariaHidden='true'; // Controls retain their real accessible labels.
    let current:HTMLElement | undefined, timer=0, last=0, dy=0;
    let flip:gsap.core.Timeline | undefined;
    function show(button:HTMLElement) {
      const content = button.dataset.anmTooltipContent;
      if (!content) return;
      const group = button.dataset.anmTooltipGroup;
      const move = current && current !== button && ((group && group===current.dataset.anmTooltipGroup) ||
        Date.now()-last < Number(d.anmFlipThreshold ?? 1000));
      flip?.kill();
      gsap.killTweensOf(tip);
      const state = move && Flip.getState(tip);
      if (!tip.isConnected) document.body.append(tip);
      tip.textContent=content;
      const rect = button.getBoundingClientRect();
      const width = tip.offsetWidth, height = tip.offsetHeight;
      let placement=d.anmPlacement || 'top';
      if (placement==='top' && rect.top < height+2*offset) placement='bottom';
      else if (placement==='bottom' && innerHeight-rect.bottom < height+2*offset) placement='top';
      if (placement==='left' && rect.left < width+2*offset) placement='right';
      else if (placement==='right' && innerWidth-rect.right < width+2*offset) placement='left';
      const top = placement==='top' ? rect.top-height-offset : placement==='bottom' ? rect.bottom+offset : rect.top+(rect.height-height)/2;
      const left = placement==='left' ? rect.left-width-offset : placement==='right' ? rect.right+offset : rect.left+(rect.width-width)/2;
      gsap.set(tip,{left:gsap.utils.clamp(offset,innerWidth-width-offset,left),top:gsap.utils.clamp(offset,innerHeight-height-offset,top),opacity:1,scale:1,y:0});
      dy = placement==='top' ? 8 : placement==='bottom' ? -8 : 0;
      if (state) flip=Flip.from(state,{duration:Number(d.anmFlipDuration ?? .3),ease:d.anmFlipEase || 'back.out(1.3)',absolute:true});
      else gsap.from(tip,{opacity:0,scale:.9,y:dy,duration:Number(d.anmEnterDuration ?? .3),ease:d.anmEnterEase || 'power3.out'});
      current=button; last=Date.now();
      emit(el,'tooltip-show',{trigger:button,content});
    }
    function hide() {
      clearTimeout(timer);
      if (!current) return;
      flip?.kill();
      gsap.to(tip,{opacity:0,scale:.9,y:dy,duration:Number(d.anmHideDuration ?? .3),
        ease:d.anmHideEase || 'power3.out',overwrite:true,onComplete:()=>tip.remove()});
      emit(el,'tooltip-hide',{trigger:current});
      current=undefined;
    }
    el.querySelectorAll<HTMLElement>('[data-anm-tooltip-trigger]').forEach(button=>{
      interact(button,signal,active=>{
        clearTimeout(timer);
        timer=window.setTimeout(active ? ()=>show(button) : hide,Number(active ? d.anmDelay ?? 0 : d.anmHideDelay ?? 100));
      });
      button.addEventListener('click',hide,{signal});
    });
    window.addEventListener('resize',hide,{signal});
    window.addEventListener('keydown',e=>{ if (e.key==='Escape') hide(); },{signal});
    return () => { clearTimeout(timer); flip?.kill(); gsap.killTweensOf(tip); tip.remove(); };
  },true);
}
