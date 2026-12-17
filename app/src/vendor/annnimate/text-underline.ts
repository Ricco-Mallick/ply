/* Ported from Annnimate "Text Underline" (annnimate.com), vendored via the Atlas library. */
import { wire } from './runtime';
import './text-underline.css';

// The Atlas preview is CSS only.
export function init(root: ParentNode = document) {
  return wire(root,'[data-anm-text-underline]',el => {
    el.classList.add('anm-underline');
    return () => el.classList.remove('anm-underline');
  }, true);
}
