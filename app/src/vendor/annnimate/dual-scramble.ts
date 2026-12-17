/* Ported from Annnimate "Dual Scramble" (annnimate.com), vendored via the Atlas library. */
import { gsap } from 'gsap';
import { ScrambleTextPlugin } from 'gsap/ScrambleTextPlugin';
import { wire, layer, settle, textTriggers } from './runtime';
import './dual-scramble.css';

gsap.registerPlugin(ScrambleTextPlugin);
const ascii = ' .\'`^",:;il!i><~+_-?][}{1)(|\\/tfjrxnuvczxyujclq0ozmwqpdbkhao*#mw&8%b@$';

export function init(root: ParentNode = document) {
  return wire(root, '[data-anm-dual-scramble]', (el,signal) => textTriggers(el,signal,() => {
    const d = el.dataset, text = el.textContent?.trim();
    if (!text) return;
    const duration = Number(d.anmDuration ?? .6), chars = d.anmChars || ascii;
    const first = d.anmColor1 || 'dual-scramble-color-1', second = d.anmColor2 || 'dual-scramble-color-2';
    const noise = text.replace(/\S/g, () => chars[Math.floor(Math.random()*chars.length)]);
    const {copy,remove} = layer(el);
    copy.dataset.anmDualScrambleLayer = '';
    copy.textContent = text;
    const tl = gsap.timeline({defaults:{duration,ease:'none'}});
    const options = {chars, speed:1, revealDelay:.1};
    tl.to(copy,{scrambleText:{...options,text:noise,oldClass:second,newClass:first}})
      .to(copy,{scrambleText:{...options,text,oldClass:first,newClass:second}},duration/text.replace(/\s/g,'').length);
    return settle(tl,remove);
  }));
}
