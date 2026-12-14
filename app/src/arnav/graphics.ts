// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
/* What AR navigation draws over the camera, in the phone's own space (metres, +y up):
   - a glowing ribbon on the floor along the route, with light running along it toward the destination,
   - chevrons on the next few metres, pointing the way,
   - a small anchor pin at every turn,
   - the destination: a tall beacon, a pulsing ring on the floor and a floating label with the name and distance,
   - during line-up, a numbered ring at every point the user has aimed at.
   The same look Google Maps Live View and indoor AR wayfinding use: a line you can follow at your feet plus a
   marker you can see from across the room. Everything is plain three.js (MIT). */
import * as THREE from 'three';

const ORANGE = 0xFF6B00, AMBER = 0xFFB15C;

export function labelSprite(text: string, sub = '', scale = .5): THREE.Sprite {
  const c = document.createElement('canvas'); c.width = 512; c.height = 160;
  const tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace;
  const mat = new THREE.SpriteMaterial({ map: tex, transparent: true, depthTest: false, depthWrite: false });
  const s = new THREE.Sprite(mat); s.scale.set(scale, scale * c.height / c.width, 1); s.renderOrder = 10;
  setLabel(s, text, sub); return s;
}
export function setLabel(s: THREE.Sprite, text: string, sub = '') {
  const tex = (s.material as THREE.SpriteMaterial).map as THREE.CanvasTexture, c = tex.image as HTMLCanvasElement, g = c.getContext('2d')!;
  g.clearRect(0, 0, c.width, c.height);
  g.fillStyle = 'rgba(11,18,32,.82)'; g.beginPath(); g.roundRect(8, 8, c.width - 16, c.height - 16, 44); g.fill();
  g.strokeStyle = 'rgba(255,138,61,.9)'; g.lineWidth = 4; g.stroke();
  g.fillStyle = '#fff'; g.textAlign = 'center'; g.textBaseline = 'middle';
  g.font = '600 52px system-ui, sans-serif'; g.fillText(text.length > 18 ? text.slice(0, 17) + '…' : text, c.width / 2, sub ? 62 : 80);
  if (sub) { g.fillStyle = '#FFB15C'; g.font = '500 36px system-ui, sans-serif'; g.fillText(sub, c.width / 2, 116); }
  tex.needsUpdate = true;
}

const ribbonMat = () => new THREE.ShaderMaterial({
  transparent: true, depthWrite: false, side: THREE.DoubleSide,
  uniforms: { t: { value: 0 }, color: { value: new THREE.Color(ORANGE) }, glow: { value: new THREE.Color(AMBER) } },
  vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
  // uv.x: metres along the route; uv.y: 0..1 across. Soft edges, light pulses running forward every 1.2 m.
  fragmentShader: `uniform float t; uniform vec3 color; uniform vec3 glow; varying vec2 vUv;
    void main(){
      float edge = smoothstep(0.0, 0.25, vUv.y) * smoothstep(1.0, 0.75, vUv.y);
      float run = fract((vUv.x - t * 1.6) / 1.2);
      float pulse = smoothstep(0.0, 0.15, run) * smoothstep(0.55, 0.15, run);
      float fade = 1.0 - smoothstep(10.0, 18.0, vUv.x);
      gl_FragColor = vec4(mix(color, glow, pulse), (0.55 + 0.4 * pulse) * edge * max(fade, 0.25));
    }`,
});

export class RouteGraphics {
  group = new THREE.Group();
  private ribbon: THREE.Mesh; private chev: THREE.InstancedMesh; private pins = new THREE.Group();
  private beacon: THREE.Mesh; private ring: THREE.Mesh; private label: THREE.Sprite; private dest = new THREE.Group();
  private pts: THREE.Vector3[] = []; private marks = new THREE.Group(); private dark = false; private reticle: THREE.Mesh;
  constructor(scene: THREE.Scene) {
    this.ribbon = new THREE.Mesh(new THREE.BufferGeometry(), ribbonMat()); this.ribbon.frustumCulled = false; this.ribbon.renderOrder = 2;
    const shape = new THREE.Shape(); shape.moveTo(-.16, -.06); shape.lineTo(0, .1); shape.lineTo(.16, -.06); shape.lineTo(.16, -.14); shape.lineTo(0, .02); shape.lineTo(-.16, -.14); shape.closePath();
    this.chev = new THREE.InstancedMesh(new THREE.ShapeGeometry(shape).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: .95, side: THREE.DoubleSide, depthWrite: false }), 20);
    this.chev.count = 0; this.chev.frustumCulled = false; this.chev.renderOrder = 3;
    this.beacon = new THREE.Mesh(new THREE.CylinderGeometry(.16, .16, 2.4, 32, 1, true).translate(0, 1.2, 0),
      new THREE.MeshBasicMaterial({ color: AMBER, transparent: true, opacity: .32, side: THREE.DoubleSide, depthWrite: false }));
    this.ring = new THREE.Mesh(new THREE.RingGeometry(.32, .4, 48).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ color: ORANGE, transparent: true, opacity: .9, depthWrite: false, side: THREE.DoubleSide }));
    this.label = labelSprite('', '', .7); this.label.position.y = 2.7;
    this.dest.add(this.beacon, this.ring, this.label); this.dest.visible = false;
    this.reticle = new THREE.Mesh(new THREE.RingGeometry(.07, .095, 40).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: .95, depthTest: false, side: THREE.DoubleSide }));
    this.reticle.visible = false; this.reticle.renderOrder = 11;
    this.group.add(this.ribbon, this.chev, this.pins, this.dest, this.marks, this.reticle); scene.add(this.group);
  }
  /** The route in phone space (floor points, y already on the floor). Empty hides it. */
  setRoute(pts: THREE.Vector3[]) {
    this.pts = pts; this.pins.clear();
    if (pts.length < 2) { this.ribbon.visible = false; this.chev.count = 0; return; }
    const pos: number[] = [], uv: number[] = [], idx: number[] = []; let d = 0; const W = .09;
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i], a = pts[Math.max(0, i - 1)], b = pts[Math.min(pts.length - 1, i + 1)];
      const dir = new THREE.Vector3().subVectors(b, a).setY(0).normalize(), side = new THREE.Vector3(-dir.z, 0, dir.x).multiplyScalar(W);
      if (i) d += p.distanceTo(pts[i - 1]);
      pos.push(p.x + side.x, p.y + .012, p.z + side.z, p.x - side.x, p.y + .012, p.z - side.z); uv.push(d, 0, d, 1);
      if (i) { const k = i * 2; idx.push(k - 2, k - 1, k, k - 1, k + 1, k); }
    }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); g.setIndex(idx);
    this.ribbon.geometry.dispose(); this.ribbon.geometry = g; this.ribbon.visible = true;
    // a pin at each turn: a thin post with a diamond on top, easy to see from across a room
    for (let i = 1; i < pts.length - 1; i++) {
      const post = new THREE.Mesh(new THREE.CylinderGeometry(.012, .012, .6, 8).translate(0, .3, 0), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: .7 }));
      const gem = new THREE.Mesh(new THREE.OctahedronGeometry(.07), new THREE.MeshBasicMaterial({ color: ORANGE }));
      gem.position.y = .68; const pin = new THREE.Group(); pin.add(post, gem); pin.position.copy(pts[i]); this.pins.add(pin);
    }
  }
  setDestination(at: THREE.Vector3 | null, name = '', sub = '') {
    this.dest.visible = !!at; if (!at) return; this.dest.position.copy(at); setLabel(this.label, name, sub);
  }
  /** A numbered ring where the user aimed during line-up. */
  addMark(at: THREE.Vector3, n: number) {
    const m = new THREE.Mesh(new THREE.RingGeometry(.1, .14, 32).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ color: 0x5CE1E6, transparent: true, opacity: .9, side: THREE.DoubleSide, depthWrite: false }));
    m.position.copy(at).y += .01; const l = labelSprite(String(n), '', .18); l.position.set(at.x, at.y + .25, at.z); this.marks.add(m, l);
  }
  clearMarks() { this.marks.clear(); }
  /** The aiming ring on the floor under the screen's centre (line-up only). */
  setReticle(at: THREE.Vector3 | null) { this.reticle.visible = !!at; if (at) this.reticle.position.set(at.x, at.y + .005, at.z); }
  /** Brighter on a dark camera image, so the line never disappears. */
  setDark(dark: boolean) { this.dark = dark; }
  tick(t: number) {
    (this.ribbon.material as THREE.ShaderMaterial).uniforms.t.value = t;
    const k = 1 + .12 * Math.sin(t * 4); this.ring.scale.set(k, 1, k); (this.beacon.material as THREE.MeshBasicMaterial).opacity = (this.dark ? .45 : .28) + .1 * Math.sin(t * 2);
    this.pins.children.forEach((p, i) => { const gem = p.children[1]; gem.rotation.y = t * 1.5 + i; gem.position.y = .68 + .04 * Math.sin(t * 3 + i); });
    // chevrons every 70 cm on the next 8 m, a wave running toward the destination
    const ps = this.pts; if (ps.length < 2) { this.chev.count = 0; return; }
    const o = new THREE.Object3D(); let n = 0, d = .5, acc = 0;
    for (let i = 1; i < ps.length && n < 20; i++) {
      const a = ps[i - 1], b = ps[i], seg = a.distanceTo(b); if (seg < 1e-6) continue; const yaw = Math.atan2(-(b.x - a.x), -(b.z - a.z));
      while (d <= acc + seg && n < 20 && d < 8) {
        const f = (d - acc) / seg; o.position.set(a.x + (b.x - a.x) * f, a.y + (b.y - a.y) * f + .016, a.z + (b.z - a.z) * f); o.rotation.set(0, yaw, 0);
        o.scale.setScalar(1 + .2 * Math.max(0, Math.sin(t * 5 - n * .8))); o.updateMatrix(); this.chev.setMatrixAt(n++, o.matrix); d += .7;
      }
      acc += seg;
    }
    this.chev.count = n; this.chev.instanceMatrix.needsUpdate = true;
  }
  dispose() { this.group.removeFromParent(); this.ribbon.geometry.dispose(); }
}
