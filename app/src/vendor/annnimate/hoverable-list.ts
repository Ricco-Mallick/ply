/* Ported from Annnimate "Hoverable List" (annnimate.com), vendored via the Atlas library. */
import { wire } from './runtime';
import { curves } from './curves';
import './hoverable-list.css';

const paths = {
      fromTop: { start: 'M 0 100 V 0 Q 50 0 100 0 V 0 H 0 z', end: 'M 0 100 V 100 Q 50 125 100 100 V 0 H 0 z' },
      fromBottom: { start: 'M 0 100 V 100 Q 75 50 100 100 V 100 z', end: 'M 0 100 V 0 Q 50 0 100 0 V 100 z' },
      toTop: { start: 'M 0 100 V 100 Q 50 50 100 100 V 0 H 0 z', end: 'M 0 100 V 0 Q 50 0 100 0 V 0 H 0 z' },
      toBottom: { start: 'M 0 100 V 0 Q 50 50 100 0 V 100 z', end: 'M 0 100 V 100 Q 50 100 100 100 V 100 z' },
};

export function init(root: ParentNode = document) {
  return wire(root, '[data-anm-hoverable-list] [data-anm-hoverable-list-item]', (el,signal) =>
    curves(el,signal,'hoverable-list',paths),true);
}
