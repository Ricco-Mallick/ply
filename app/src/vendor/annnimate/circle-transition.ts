/* Ported from Annnimate "Circle Transition" (annnimate.com), vendored via the Atlas library. */
import { wire } from './runtime';
import './circle-transition.css';

// Use the demo's cross-document origin and reveal phase with native snapshots.
// No navigation interception, cover wait or SPA router.
export function init(root: ParentNode = document) {
  return wire(root,'[data-anm-circle-transition]',(el,signal)=>{
    const key = 'anm-cirtr-origin', html = document.documentElement;
    const phase = (phase:string)=>document.dispatchEvent(new CustomEvent('anm:page-transition',{detail:{phase}}));
    const clear = () => {
      delete html.dataset.anmCirtrRunning;
      for (const property of ['x','y','duration']) html.style.removeProperty('--cirtr-'+property);
    };
    el.addEventListener('click',event=>{
      if (event.defaultPrevented || event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      const link = event.target instanceof Element && event.target.closest<HTMLAnchorElement>('a[href]');
      if (!link || link.origin!==location.origin || link.matches('[download],[target],[data-anm-cirtr-skip]') ||
          (link.pathname===location.pathname && link.search===location.search)) return;
      const rect=link.getBoundingClientRect();
      const x=Math.round(event.detail ? event.clientX : rect.left+rect.width/2);
      const y=Math.round(event.detail ? event.clientY : rect.top+rect.height/2);
      try { sessionStorage.setItem(key,JSON.stringify({href:link.href,x,y})); } catch { /* centered fallback */ }
    },{signal});
    window.addEventListener('pagereveal',event=>{
      const transition = (event as PageRevealEvent).viewTransition;
      try {
        const raw=sessionStorage.getItem(key);
        sessionStorage.removeItem(key);
        if (raw && transition) {
          const {href,x,y}=JSON.parse(raw);
          if (href===location.href) {
            html.style.setProperty('--cirtr-x',x+'px');
            html.style.setProperty('--cirtr-y',y+'px');
          }
        }
      } catch { /* storage may be disabled */ }
      if (!transition) return;
      html.dataset.anmCirtrRunning='';
      html.style.setProperty('--cirtr-duration',(el.dataset.anmDuration || '.42')+'s');
      phase('start');
      transition.ready.then(()=>phase('enter'),()=>{});
      transition.finished.finally(()=>{ clear(); phase('end'); }).catch(()=>{});
    },{signal});
    return clear;
  });
}
