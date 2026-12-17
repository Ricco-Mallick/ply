/* Ported from Annnimate "Text Reveal" (annnimate.com), vendored via the Atlas library. */
import { gsap } from 'gsap';
import { wire } from './runtime';
import { splitOnEnter,unit } from './split';
import './text-reveal.css';

export function init(root: ParentNode = document) {
  return wire(root, '[data-anm-scroll-text-reveal]', el => {
    const d = el.dataset, type = unit(d.anmType);
    const [duration,stagger] = {lines:[.8,.08],words:[.6,.06],chars:[.4,.01]}[type];
    return splitOnEnter(el, 'scroll-text-reveal', {
      type: {lines:'lines',words:'lines,words',chars:'lines,words,chars'}[type],
      mask:'lines', linesClass:'split-line', wordsClass:'split-word', charsClass:'split-char'
    }, split => gsap.fromTo(split[type], {yPercent:Number(d.anmYPercent ?? 110)}, {
      yPercent:0, duration:Number(d.anmDuration ?? duration), stagger:Number(d.anmStagger ?? stagger),
      ease:d.anmEase || 'expo.out', force3D:true
    }));
  });
}
