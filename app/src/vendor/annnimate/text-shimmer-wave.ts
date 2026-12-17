/* Ported from Annnimate "Text Shimmer Wave" (annnimate.com), vendored via the Atlas library. */
import { gsap } from 'gsap';
import { wire } from './runtime';
import { splitOnEnter } from './split';
import './text-shimmer-wave.css';

export function init(root: ParentNode = document) {
  return wire(root, '[data-anm-text-shimmer-wave]', el => splitOnEnter(el, 'text-shimmer-wave', {type:'chars'}, ({chars}) => {
    const d = el.dataset, duration = Number(d.anmDuration ?? 1);
    const step = duration / Number(d.anmSpread || 1) / chars.length;
    const tl = gsap.timeline();
    gsap.set(chars, {color:d.anmBaseColor || 'var(--muted)', force3D:true, transformOrigin:'center center', transformStyle:'preserve-3d'});
    // One out-and-back wave per status change, without the preview's infinite repeat.
    chars.forEach((char,i) => tl.to(char, {
      color:d.anmHighlightColor || 'var(--glow)', z:Number(d.anmZDistance ?? 10), x:Number(d.anmXDistance ?? 2),
      y:Number(d.anmYDistance ?? -2), scale:Number(d.anmScale ?? 1.1), rotateY:Number(d.anmRotateY ?? 10),
      duration:duration/2, ease:'sine.inOut', force3D:true, repeat:1, yoyo:true
    }, i*step));
    return tl;
  }));
}
