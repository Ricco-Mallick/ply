/* Ported from Annnimate "Cinematic Text" (annnimate.com), vendored via the Atlas library. */
import { gsap } from 'gsap';
import { wire } from './runtime';
import { splitOnEnter,unit } from './split';
import './cinematic-text.css';

export function init(root: ParentNode = document) {
  return wire(root, '[data-anm-cinematic-text]', el => {
    const d = el.dataset, type = unit(d.anmSplit), direction = d.anmDirection || 'right';
    const distance = Number(d.anmDistance ?? 40);
    const stagger = Number(d.anmStagger ?? {chars:.03,words:.08,lines:.15}[type]);
    return splitOnEnter(el, 'cinematic-text', {type}, split => {
      const tl = gsap.timeline();
      split[type].forEach((part,i) => {
        const left = direction === 'left' || (direction !== 'right' && i%2 === 0);
        tl.fromTo(part, {autoAlpha:0, x:left ? -distance : distance}, {
          autoAlpha:1, x:0, force3D:true, duration:Number(d.anmDuration ?? .6), ease:d.anmEase || 'expo.out'
        }, i*stagger);
      });
      return tl;
    });
  });
}
