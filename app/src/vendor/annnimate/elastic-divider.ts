/* Ported from Annnimate "Elastic Divider" (annnimate.com), vendored via the Atlas library. */
import { gsap } from 'gsap';
import { wire } from './runtime';
import './elastic-divider.css';

export function init(root: ParentNode = document) {
  return wire(root,'[data-anm-elastic-divider]',(el,signal) => {
    const svg = el.querySelector('svg[data-anm-elastic-divider-svg]');
    const path = el.querySelector('path[data-anm-elastic-divider-path]');
    if (!svg || !path) return;
    const d = el.dataset, clamp = gsap.utils.clamp;
    const weight = clamp(.25,8,Number(d.anmWeight ?? 1)), frequency = clamp(.1,12,Number(d.anmFrequency ?? 2.6));
    const duration = 4.5*clamp(.05,6,Number(d.anmDamping ?? .72));
    const ease = 'elastic.out(1,'+clamp(.05,1,1/(frequency*duration)).toFixed(3)+')';
    const sensitivity = Number(d.anmSensitivity ?? 1), max = Number(d.anmMaxAmplitude ?? 38);
    const point = {x:0,y:0};
    let width=0, mid=0, last:PointerEvent | undefined, tl:gsap.core.Timeline | undefined;
    const render = () => path.setAttribute('d',`M0,${mid} Q${point.x.toFixed(2)},${(mid+2*point.y).toFixed(2)} ${width},${mid}`);
    function resize() {
      width=el.clientWidth;
      mid=Math.round(el.clientHeight/2)+(Math.round(weight)%2 ? .5 : 0);
      svg!.setAttribute('viewBox',`0 0 ${width} ${el.clientHeight}`);
      point.x=clamp(width*.12,width*.88,point.x || width/2);
      render();
    }
    path.setAttribute('stroke',d.anmColor || 'var(--amber)');
    path.setAttribute('stroke-width',String(weight));
    resize();
    const observer = new ResizeObserver(resize);
    observer.observe(el);
    el.addEventListener('pointermove',e=>{
      if (e.pointerType === 'touch') return;
      if (last) {
        const rect = el.getBoundingClientRect(), y = rect.top+mid;
        if ((last.clientY-y)*(e.clientY-y)<0) {
          const dt = Math.max((e.timeStamp-last.timeStamp)/1000,.004);
          const speed = Math.hypot(e.clientX-last.clientX,e.clientY-last.clientY)/dt;
          const amplitude = clamp(3,max,.014*speed*sensitivity)*(e.clientY>last.clientY ? 1 : -1);
          tl?.kill();
          tl=gsap.timeline({onUpdate:render}).to(point,{x:clamp(.12*width,.88*width,e.clientX-rect.left),
            y:amplitude,duration:.09,ease:'sine.out'}).to(point,{y:0,duration,ease});
        }
      }
      last=e;
    },{signal});
    el.addEventListener('pointerleave',()=>{ last=undefined; },{signal});
    return () => { observer.disconnect(); tl?.kill(); point.y=0; render(); };
  },true);
}
