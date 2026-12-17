/* Ported from Annnimate "Custom Cursor" (annnimate.com), vendored via the Atlas library. */
import { gsap } from 'gsap';
import { wire } from './runtime';
import './custom-cursor.css';

export function init(root: ParentNode = document) {
  return wire(root,'[data-anm-custom-cursor]',(el,signal)=>{
    if (navigator.maxTouchPoints || el.closest('[data-motion="walk"],[data-motion="lab"],[data-motion="model"]')) return;
    const cursor = document.createElement('div'), text = document.createElement('div');
    cursor.className='anm-cursor';
    cursor.ariaHidden='true';
    cursor.style.setProperty('--anm-cursor-size',(el.dataset.anmCursorSize || '48')+'px');
    text.className='anm-cursor-text';
    cursor.append(text);
    document.body.append(cursor);
    gsap.set(text,{xPercent:-50,yPercent:-50,y:-20,scale:0,force3D:true});
    let previous=0, velocity=0, label:HTMLElement | null = null;
    function hide() {
      cursor.classList.remove('is-visible');
      previous=velocity=0;
    }
    el.addEventListener('pointermove',e=>{
      if (e.pointerType==='touch' || !(e.target instanceof Element) ||
          e.target.closest('canvas,video,iframe,input,textarea,select,.an-ui.live,.live,.ar-scan')) return hide();
      const visible=cursor.classList.contains('is-visible');
      gsap.to(cursor,{x:e.clientX,y:e.clientY,force3D:true,overwrite:true,
        ease:el.dataset.anmCursorEase || 'expo.out',duration:visible ? Number(el.dataset.anmCursorSpeed ?? .7) : 0});
      cursor.classList.add('is-visible');
      cursor.classList.toggle('is-hovering-link',!!e.target.closest('a,button,[role="button"]'));
      const next=e.target.closest<HTMLElement>('[data-anm-cursor-text]');
      if (next!==label) {
        label=next;
        cursor.classList.toggle('is-text',!!label);
        gsap.killTweensOf(text);
        if (label) {
          text.textContent=label.dataset.anmCursorText || '';
          text.style.backgroundColor=label.dataset.anmCursorBg || '';
          text.style.color=label.dataset.anmCursorColor || '';
          gsap.fromTo(text,{scale:0},{scale:1,duration:.35,ease:'back.out(1.7)'});
        } else gsap.to(text,{scale:0,rotation:0,duration:.25,ease:'power2.inOut'});
      }
      // Sample velocity on actual input. No permanent animation frame loop.
      velocity=.7*velocity+.3*(visible ? e.clientX-previous : 0);
      previous=e.clientX;
      if (label) gsap.to(text,{rotation:gsap.utils.clamp(-35,35,.5*velocity),duration:.2,overwrite:'auto'});
    },{signal});
    el.addEventListener('pointerleave',hide,{signal});
    window.addEventListener('blur',hide,{signal});
    window.addEventListener('scroll',hide,{signal,capture:true,passive:true});
    return () => { gsap.killTweensOf([cursor,text]); cursor.remove(); };
  },true);
}
