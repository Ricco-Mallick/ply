/* Ported from Annnimate "Text Scramble" (annnimate.com), vendored via the Atlas library. */
import { gsap } from 'gsap';
import { wire, layer, settle, textTriggers, emit } from './runtime';
import './text-scramble.css';

const sets: Record<string,string> = {
  uppercase:'ABCDEFGHIJKLMNOPQRSTUVWXYZ', lowercase:'abcdefghijklmnopqrstuvwxyz', numbers:'0123456789',
  symbols:'!@#$%^&*()_+-=[]{}|;:\'",.<>?/', binary:'01', mixed:'abcdefghijklmnopqrstuvwxyz0123456789'
};
const pick = (chars:string) => chars[Math.floor(Math.random()*chars.length)];

function widths(el: HTMLElement, text: string) {
  const range = document.createRange();
  el.textContent = text;
  const scale = el.offsetWidth && el.getBoundingClientRect().width / el.offsetWidth || 1;
  return text.split('').map((_, i) => {
    range.setStart(el.firstChild!, i);
    range.setEnd(el.firstChild!, i+1);
    return range.getBoundingClientRect().width / scale;
  });
}

export function init(root: ParentNode = document) {
  return wire(root, '[data-anm-text-scramble]', (el,signal) => textTriggers(el,signal,() => {
    const d = el.dataset, original = el.textContent?.trim() || '', text = d.anmText || original;
    if (!text) return;
    const chars = d.anmCustomCharset || sets[d.anmCharset || 'mixed'] || sets.mixed;
    const speed = Math.max(.01, Number(d.anmScrambleSpeed ?? .03));
    const ticks = Math.max(1, Math.floor(Number(d.anmDuration ?? .8)/speed));
    const {copy,remove} = layer(el);
    const alphabet = widths(copy,chars), sizes = widths(copy,text);
    copy.replaceChildren();
    let word: HTMLSpanElement | undefined;
    const tl = gsap.timeline();
    text.split('').forEach((end,i) => {
      if (end === ' ') { copy.append(' '); word = undefined; return; }
      if (!word) { word = document.createElement('span'); copy.append(word); }
      // The demo samples only glyphs that fit the resolved character's advance.
      const fits = (min:number) => chars.split('').filter((_,j) => alphabet[j] <= sizes[i]+.5 && alphabet[j] >= min).join('');
      const pool = fits(.6*sizes[i]) || fits(0) || chars[alphabet.indexOf(Math.min(...alphabet))];
      const cell = document.createElement('span');
      cell.style.width = sizes[i]+'px';
      cell.textContent = d.anmReveal === 'false' ? original[i] || ' ' : pick(pool);
      word.append(cell);
      for (let tick=0; tick<ticks; tick++) {
        tl.call(() => { cell.textContent = tick === ticks-1 ? end : pick(pool); }, [], i*Number(d.anmStagger ?? .02)+tick*speed);
      }
    });
    emit(el,'text-scramble-enter');
    return settle(tl, () => { remove(); emit(el,'text-scramble-complete'); });
  }));
}
