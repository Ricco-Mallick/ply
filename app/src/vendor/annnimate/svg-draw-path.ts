/* Ported from Annnimate "SVG Draw Path" (annnimate.com), vendored via the Atlas library. */
import { gsap } from 'gsap';
import { DrawSVGPlugin } from 'gsap/DrawSVGPlugin';
import { wire, enter, settle, emit } from './runtime';
import './svg-draw-path.css';

gsap.registerPlugin(DrawSVGPlugin);
export function init(root: ParentNode = document) {
  return wire<SVGPathElement>(root,'[data-anm-svg-draw-path]',el => enter(el,() => {
    const d = el.dataset;
    const ghost = el.cloneNode(true) as SVGPathElement;
    if (d.anmShowGhost !== 'false') {
      ghost.removeAttribute('id');
      delete ghost.dataset.anmSvgDrawPath;
      ghost.dataset.anmSvgGhost='true';
      ghost.ariaHidden='true';
      ghost.style.opacity=d.anmGhostOpacity || '.2';
      el.before(ghost);
    }
    const tween = gsap.fromTo(el,{drawSVG:d.anmDrawFrom || '0%'},{
      drawSVG:d.anmDrawTo || '100%',duration:Number(d.anmDuration ?? 1.5),ease:d.anmEase || 'power2.out',
      ...(d.anmStrokeColor && {stroke:d.anmStrokeColor})
    });
    emit(el,'svg-draw-path-enter',{mode:'onEnter'});
    return settle(tween,()=>{ tween.revert(); ghost.remove(); emit(el,'svg-draw-path-complete',{mode:'onEnter'}); });
  }));
}
