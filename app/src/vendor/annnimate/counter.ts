/* Ported from Annnimate "Counter" (annnimate.com), vendored via the Atlas library. */
import { gsap } from 'gsap';
import { emit, enter, layer, settle, wire } from './runtime';
import './counter.css';

function part(parent: HTMLElement, name:string, text='') {
  const item = document.createElement('span');
  item.dataset.anmCounterPart = name;
  item.textContent = text;
  parent.append(item);
  return item;
}

export function init(root: ParentNode = document) {
  return wire(root,'[data-anm-counter]', el => enter(el, () => {
    const d = el.dataset, raw = (d.anmCounter || el.textContent || '').replaceAll(',','');
    const value = Number(raw), from = Number(d.anmFrom || 0);
    if (!raw || !Number.isFinite(value)) return;
    const decimals = Number(d.anmDecimals ?? raw.split('.')[1]?.length ?? 0);
    const duration = Number(d.anmDuration ?? 1), ease = d.anmEase || 'power3.inOut';
    const prefix = d.anmPrefix || '', suffix = d.anmSuffix || '';
    const format = (n:number) => {
      const parts = n.toFixed(decimals).split('.');
      if (d.anmNoComma !== 'true') parts[0] = parts[0].replace(/\B(?=(\d{3})+(?!\d))/g,',');
      return parts.join('.');
    };
    const {copy,remove} = layer(el);
    const tl = gsap.timeline({delay:Number(d.anmDelay || 0),defaults:{duration,ease}});
    if (d.anmMode === 'count') {
      const state = {value:from};
      const render = () => { copy.textContent = prefix+format(state.value)+suffix; };
      render();
      tl.to(state,{value,onUpdate:render});
    } else {
      const cycles = Number(d.anmCycles || 0), stagger = Number(d.anmStagger ?? .1);
      const target = raw.startsWith('0') ? raw : Math.abs(value).toFixed(decimals);
      const digits = target.replace('.','').padStart(Math.abs(from).toFixed(decimals).replace('.','').length,'0');
      if (prefix) part(copy,'prefix',prefix);
      if (from < 0 || value < 0) {
        const sign = part(copy,'sign','-');
        tl.fromTo(sign,{opacity:Number(from<0)},{opacity:Number(value<0),duration:.3*duration},0);
      }
      const row = part(copy,'digits');
      [...digits].forEach((digit,i) => {
        const place = digits.length-i-1, whole = place-decimals;
        if (d.anmNoComma !== 'true' && i && whole >= 0 && (whole+1)%3 === 0) part(row,'comma',',');
        if (decimals && place+1 === decimals) part(row,'decimal','.');
        const roller = part(part(row,'digit-wrap'),'digit-roller');
        for (let cycle=0;cycle<=cycles;cycle++) for (let n=0;n<10;n++) {
          const glyph = document.createElement('span');
          glyph.textContent = String(n);
          roller.append(glyph);
        }
        tl.to(roller,{y:-1.2*(10*cycles+Number(digit))+'em',force3D:true},place*stagger);
      });
      if (suffix) part(copy,'suffix',suffix);
    }
    emit(el,'counter-start',{value});
    return settle(tl, () => { remove(); emit(el,'counter-complete',{value}); });
  },'top 97%'));
}
