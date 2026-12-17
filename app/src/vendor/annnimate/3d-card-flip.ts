/* Ported from Annnimate "3D Card Flip" (annnimate.com), vendored via the Atlas library. */
import { gsap } from 'gsap';
import { wire } from './runtime';
import './3d-card-flip.css';

export function init(root: ParentNode = document) {
  return wire(root,'[data-anm-3d-card-flip]',(el,signal) => {
    const d = el.dataset;
    const glare = d.anmGlare === 'true' && el.querySelector('[data-anm-3d-card-flip-glare]');
    const factor = (d.anmInverse === 'true' ? -1 : 1)/(50/(Number(d.anmMaxTilt ?? 15)/15));
    const base = {duration:Number(d.anmDuration ?? .6),ease:'power2.out',force3D:true,overwrite:true};
    let bounds: DOMRect | undefined;
    el.addEventListener('pointerenter', e => {
      if (e.pointerType === 'touch' || el.matches(':disabled')) return;
      bounds = el.getBoundingClientRect();
      gsap.to(el,{...base,scale:Number(d.anmScale ?? 1.1),rotationX:0,rotationY:0,transformPerspective:Number(d.anmPerspective ?? 500)});
    },{signal});
    el.addEventListener('pointermove', e => {
      if (!bounds || e.pointerType === 'touch') return;
      const x = e.clientX-bounds.left-bounds.width/2, y = e.clientY-bounds.top-bounds.height/2;
      const rotationX = y*factor, rotationY = -x*factor;
      const props:gsap.TweenVars = {...base,scale:Number(d.anmScale ?? 1.1),rotationX,rotationY,transformPerspective:Number(d.anmPerspective ?? 500)};
      if (d.anmShadow === 'true') props.boxShadow = `${-5*rotationY}px ${5*rotationX}px ${20+Math.hypot(x,y)/120}px 6px ${d.anmShadowColor || '#0005'}`;
      gsap.to(el,props);
      if (glare) gsap.to(glare,{autoAlpha:1,overwrite:true,
        backgroundImage:`radial-gradient(circle at ${2*x+bounds.width/2}px ${2*y+bounds.height/2}px, #ffd97340, #0000000f)`});
    },{signal});
    function leave() {
      if (!bounds) return;
      bounds = undefined;
      gsap.to(el,{...base,scale:1,rotationX:0,rotationY:0,clearProps:'transform,boxShadow'});
      if (glare) gsap.to(glare,{...base,autoAlpha:0});
    }
    el.addEventListener('pointerleave',leave,{signal});
    el.addEventListener('pointercancel',leave,{signal});
    return () => {
      gsap.killTweensOf(el);
      gsap.set(el,{clearProps:'transform,boxShadow'});
      if (glare) { gsap.killTweensOf(glare); gsap.set(glare,{clearProps:'opacity,visibility,backgroundImage'}); }
    };
  },true);
}
