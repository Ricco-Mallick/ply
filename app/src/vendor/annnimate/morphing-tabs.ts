/* Ported from Annnimate "Morphing Tabs" (annnimate.com), vendored via the Atlas library. */
import { gsap } from 'gsap';
import { wire } from './runtime';
import './morphing-tabs.css';

// Port the moving pill and inverse-label masks only. Ply owns selection, tab stops and view changes.
export function init(root: ParentNode = document) {
  return wire(root,'[data-anm-morphing-tabs]',el => {
    const list = el.querySelector<HTMLElement>('[data-anm-mtab-list]') || el;
    const tabs = [...list.querySelectorAll<HTMLElement>('[data-anm-mtab-tab]')];
    if (!tabs.length) return;
    const pill = document.createElement('span');
    pill.className='mtab_pill';
    pill.ariaHidden='true';
    list.append(pill);
    const labels = tabs.map(tab => {
      const inv = document.createElement('span');
      inv.dataset.anmMtabInv='';
      inv.ariaHidden='true';
      inv.textContent=tab.textContent;
      tab.append(inv);
      return inv;
    });
    const box={left:0,width:0};
    let tween:gsap.core.Tween | undefined;
    let metrics: {x:number; w:number}[]=[];
    function render() {
      pill.style.left=box.left+'px';
      pill.style.width=box.width+'px';
      labels.forEach((label,i)=>{
        const {x,w}=metrics[i];
        const start=Math.max(box.left,x), end=Math.min(box.left+box.width,x+w);
        label.style.setProperty('--mtab-inv-left',(end<=start ? w : start-x)+'px');
        label.style.setProperty('--mtab-inv-right',(end<=start ? 0 : x+w-end)+'px');
      });
    }
    function update(animate:boolean) {
      const index = tabs.findIndex(tab=>tab.matches('.on,[aria-checked=true],[aria-selected=true]'));
      tween?.kill();
      list.classList.toggle('mtab-ready',index>=0);
      if (index<0) return;
      metrics=tabs.map(tab=>({x:tab.offsetLeft,w:tab.offsetWidth}));
      const target = tabs[index], left=target.offsetLeft, width=target.offsetWidth;
      pill.style.top=target.offsetTop+'px';
      pill.style.height=target.offsetHeight+'px';
      if (!animate || !box.width) { Object.assign(box,{left,width}); render(); return; }
      tween=gsap.to(box,{left,width,duration:.55*Number(el.dataset.anmDuration ?? .7),
        ease:el.dataset.anmEase || 'annnimateInOut',onUpdate:render});
    }
    const resize = new ResizeObserver(()=>update(false));
    const selection = new MutationObserver(()=>update(true));
    tabs.forEach(tab=>{
      resize.observe(tab);
      selection.observe(tab,{attributes:true,attributeFilter:['class','aria-checked','aria-selected']});
    });
    update(false);
    return () => {
      resize.disconnect(); selection.disconnect(); tween?.kill();
      labels.forEach(label=>label.remove()); pill.remove(); list.classList.remove('mtab-ready');
    };
  });
}
