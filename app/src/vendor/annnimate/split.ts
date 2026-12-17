import { gsap } from 'gsap';
import { SplitText } from 'gsap/SplitText';
import { enter, layer, settle, emit, type Cleanup } from './runtime';

gsap.registerPlugin(SplitText);
export type Unit = 'chars' | 'lines' | 'words';
export function unit(value?:string): Unit {
  return value === 'chars' || value === 'words' ? value : 'lines';
}

export function splitOnEnter(el: HTMLElement, name: string, options: SplitText.Vars,
    play: (split: SplitText) => gsap.core.Animation) {
  return enter(el, () => {
    const targets = el.dataset.anmTarget ? [...el.querySelectorAll<HTMLElement>(el.dataset.anmTarget)] : [el];
    const stops: Cleanup[] = [];
    let disposed = false;
    // As in the demos, wait for final font metrics before measuring lines.
    document.fonts.ready.then(() => {
      if (disposed || document.hidden) return;
      for (const target of targets) {
        if (!target.isConnected || !target.textContent?.trim()) continue;
        const nodes = [...target.childNodes].map(n => n.cloneNode(true));
        const {copy,remove} = layer(target);
        copy.append(...nodes);
        const split = SplitText.create(copy, { tag:'span', aria:'none', ...options });
        emit(el, name+'-enter');
        stops.push(settle(play(split), () => {
          split.revert(); remove();
          if (!disposed) emit(el, name+'-complete');
        }));
      }
    });
    return () => { disposed = true; stops.forEach(stop => stop()); };
  });
}
