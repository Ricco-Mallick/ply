/* Ported from Annnimate "Character Appear" (annnimate.com), vendored via the Atlas library. */
import { gsap } from 'gsap';
import { wire } from './runtime';
import { splitOnEnter } from './split';
import './character-appear.css';

export function init(root: ParentNode = document) {
  return wire(root, '[data-anm-scroll-character-appear]', el => {
    const d = el.dataset, stagger = Number(d.anmStagger ?? .02);
    return splitOnEnter(el, 'scroll-character-appear', {type:'chars', charsClass:'split-char'}, ({chars}) =>
      gsap.fromTo(chars, {autoAlpha:0}, {autoAlpha:1, force3D:true, duration:Number(d.anmDuration ?? .5),
        ease:d.anmEase || 'expo.out', stagger:d.anmRandom === 'true' ? {amount:stagger*chars.length, from:'random'} : stagger}));
  });
}
