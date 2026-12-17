import { gsap } from 'gsap';
import { interact } from './runtime';

export function curves(el: HTMLElement, signal: AbortSignal, name: string,
  paths:Record<string,{start:string;end:string}>, direction = 'vertical') {
  const attr = 'data-anm-'+name+'-path';
  const existing = el.querySelector<SVGPathElement>('['+attr+']');
  const svg = document.createElementNS('http://www.w3.org/2000/svg','svg');
  const path = existing || document.createElementNS(svg.namespaceURI!,'path');
  const initial = path.getAttribute('d');
  if (!existing) {
    svg.setAttribute('viewBox','0 0 100 100');
    svg.setAttribute('preserveAspectRatio','none');
    svg.setAttribute('aria-hidden','true');
    svg.setAttribute('data-anm-'+name+'-bg','');
    path.setAttribute(attr,'');
    svg.append(path);
    el.append(svg);
  }
  const d = el.dataset;
  if (d.anmColor) svg.style.fill = d.anmColor;
  interact(el,signal,(active,event) => {
    const rect = el.getBoundingClientRect();
    const edges: Record<string,number> = {};
    if (direction !== 'horizontal') {
      edges.Top = event ? Math.abs(event.clientY-rect.top) : Infinity;
      edges.Bottom = event ? Math.abs(rect.bottom-event.clientY) : 0;
    }
    if (direction !== 'vertical') {
      edges.Left = event ? Math.abs(event.clientX-rect.left) : 0;
      edges.Right = event ? Math.abs(rect.right-event.clientX) : Infinity;
    }
    const closest = Object.keys(edges).reduce((a,b) => edges[a] <= edges[b] ? a : b);
    const {start,end} = paths[(active ? 'from' : 'to')+closest];
    gsap.killTweensOf(path);
    gsap.fromTo(path,{attr:{d:start}},{attr:{d:end},duration:Number(d.anmDuration ?? .5),ease:d.anmEase || 'power3.out'});
  });
  return () => {
    gsap.killTweensOf(path);
    if (!existing) svg.remove();
    else if (initial) path.setAttribute('d',initial);
    else path.removeAttribute('d');
  };
}
