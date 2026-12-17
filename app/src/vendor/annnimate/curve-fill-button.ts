/* Ported from Annnimate "Curve Fill Button" (annnimate.com), vendored via the Atlas library. */
import { wire } from './runtime';
import { curves } from './curves';
import './curve-fill-button.css';

const paths = {
          fromTop: { start: 'M 0 100 V 0 Q 50 0 100 0 V 0 H 0 z', end: 'M 0 100 V 100 Q 50 125 100 100 V 0 H 0 z' },
          fromBottom: { start: 'M 0 100 V 100 Q 50 75 100 100 V 100 z', end: 'M 0 100 V 0 Q 50 0 100 0 V 100 z' },
          fromLeft: { start: 'M 0 0 H 0 Q 0 50 0 100 H 0 V 0 z', end: 'M 0 0 H 100 Q 105 50 100 100 H 0 V 0 z' },
          fromRight: { start: 'M 100 0 H 100 Q 100 50 100 100 H 100 V 0 z', end: 'M 100 0 H 0 Q -5 50 0 100 H 100 V 0 z' },
          toTop: { start: 'M 0 100 V 100 Q 50 60 100 100 V 0 H 0 z', end: 'M 0 100 V 0 Q 50 -25 100 0 V 0 H 0 z' },
          toBottom: { start: 'M 0 100 V 0 Q 50 40 100 0 V 100 z', end: 'M 0 100 V 100 Q 50 125 100 100 V 100 z' },
          toLeft: { start: 'M 0 0 H 100 Q 95 50 100 100 H 0 V 0 z', end: 'M 0 0 H 0 Q -5 50 0 100 H 0 V 0 z' },
          toRight: { start: 'M 100 0 H 0 Q 5 50 0 100 H 100 V 0 z', end: 'M 100 0 H 100 Q 105 50 100 100 H 100 V 0 z' },
};

export function init(root: ParentNode = document) {
  return wire(root, '[data-anm-curve-fill-button]', (el,signal) =>
    curves(el,signal,'curve-fill-button',paths,el.dataset.anmDirection || 'both'),true);
}
