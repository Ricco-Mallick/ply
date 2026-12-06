// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
/* The coverage check in AR (Android Chrome WebXR): the camera view with the walls the quick solve says were never
   filmed head-on drawn where they are. The phone locks onto the printed anchor sheet that was filmed at the start
   (shared/anchorLock.ts); then each gap is a red curtain on its wall, knee to head height, and a numbered ring on the
   floor marks where to stand to film it, with an arrow toward the wall. The sheet itself gets a green outline: if it
   sits on the paper, everything else is in place too. */
import * as THREE from 'three';
import { AnchorLock, type Anchor, type LockState } from '../../shared/anchorLock';
import type { CoverageGap } from './backend';

export const CURTAIN = { from: .3, to: 2.2 };

export interface CovArStats { tracking: 'starting' | 'ok' | 'lost'; lock: LockState; seenId: number | null; spreadCm: number | null; nearest: { n: number; dist: number } | null }

function label(n: number): THREE.Sprite {
  const c = document.createElement('canvas'); c.width = c.height = 128; const g = c.getContext('2d')!;
  g.fillStyle = '#F2555A'; g.beginPath(); g.arc(64, 64, 58, 0, Math.PI * 2); g.fill();
  g.fillStyle = '#fff'; g.font = 'bold 72px system-ui, sans-serif'; g.textAlign = 'center'; g.textBaseline = 'middle'; g.fillText(String(n), 64, 70);
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), depthTest: false, transparent: true }));
  s.scale.set(.28, .28, .28); return s;
}

/** The overlay in twin coordinates (metres, +y up, floor y = 0): one curtain, ring, arrow and number per gap. */
export function buildOverlay(gaps: CoverageGap[], anchors: Anchor[]): THREE.Group {
  const g = new THREE.Group();
  const red = new THREE.MeshBasicMaterial({ color: 0xF2555A, transparent: true, opacity: .32, side: THREE.DoubleSide, depthWrite: false });
  const edge = new THREE.LineBasicMaterial({ color: 0xF2555A });
  gaps.forEach((gap, i) => {
    const [a, b] = gap.ends ?? [gap.centre, gap.centre];
    const len = Math.max(.3, Math.hypot(b[0] - a[0], b[1] - a[1])), h = CURTAIN.to - CURTAIN.from;
    const curtain = new THREE.Mesh(new THREE.PlaneGeometry(len, h), red);
    curtain.position.set((a[0] + b[0]) / 2, CURTAIN.from + h / 2, (a[1] + b[1]) / 2);
    curtain.rotation.y = -Math.atan2(b[1] - a[1], b[0] - a[0]);
    g.add(curtain);
    const box = new THREE.LineSegments(new THREE.EdgesGeometry(new THREE.PlaneGeometry(len, h)), edge);
    box.position.copy(curtain.position); box.rotation.copy(curtain.rotation); g.add(box);
    const n = label(i + 1); n.position.set(curtain.position.x, CURTAIN.to + .2, curtain.position.z); g.add(n);
    // where to stand: a ring on the floor, its number, and an arrow toward the wall
    const [sx, sz] = gap.standAt;
    const ring = new THREE.Mesh(new THREE.RingGeometry(.22, .3, 40), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: .9, side: THREE.DoubleSide }));
    ring.rotation.x = -Math.PI / 2; ring.position.set(sx, .01, sz); g.add(ring);
    const n2 = label(i + 1); n2.position.set(sx, .45, sz); n2.scale.setScalar(.2); g.add(n2);
    const dx = gap.centre[0] - sx, dz = gap.centre[1] - sz, d = Math.hypot(dx, dz);
    if (d > .4) {
      const arrow = new THREE.ArrowHelper(new THREE.Vector3(dx / d, 0, dz / d), new THREE.Vector3(sx, .02, sz), Math.min(1.2, d - .2), 0xffffff, .25, .18);
      g.add(arrow);
    }
  });
  for (const an of anchors) {  // the sheet's outline: the check that the lock is right
    if (!an.corners || an.corners.length !== 4) continue;
    const pts = [...an.corners, an.corners[0]].map(c => new THREE.Vector3(c[0], c[1], c[2]));
    g.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({ color: 0x3DDC97 })));
  }
  return g;
}

export class CoverageAr {
  stats: CovArStats = { tracking: 'starting', lock: 'searching', seenId: null, spreadCm: null, nearest: null };
  private renderer!: THREE.WebGLRenderer; private scene = new THREE.Scene(); private cam = new THREE.PerspectiveCamera();
  private session: any = null; private lock: AnchorLock; private overlay: THREE.Group; private frameNo = 0;
  private listeners = new Set<() => void>();
  constructor(private gaps: CoverageGap[], anchors: Anchor[]) {
    this.lock = new AnchorLock(anchors);
    this.overlay = buildOverlay(gaps, anchors); this.overlay.matrixAutoUpdate = false; this.overlay.visible = false; this.scene.add(this.overlay);
  }
  on(f: () => void) { this.listeners.add(f); return () => { this.listeners.delete(f); }; }
  private emit() { this.listeners.forEach(f => f()); }

  async start(hud: HTMLElement) {
    this.session = await (navigator as any).xr.requestSession('immersive-ar', {
      requiredFeatures: ['local-floor', 'camera-access'], optionalFeatures: ['dom-overlay'], domOverlay: { root: hud } });
    this.renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true }); this.renderer.setPixelRatio(1);
    this.renderer.xr.enabled = true; this.renderer.xr.setReferenceSpaceType('local-floor'); await this.renderer.xr.setSession(this.session);
    this.session.addEventListener('end', () => { this.renderer.setAnimationLoop(null); this.renderer.dispose(); this.emit(); });
    this.renderer.setAnimationLoop((_t: number, frame: any) => this.onFrame(frame));
  }
  stop() { try { this.session?.end(); } catch { /* already ended */ } }
  relock() { this.lock.reset(); this.overlay.visible = false; this.stats.lock = 'searching'; this.emit(); }

  private onFrame(frame: any) {
    if (!frame) return; this.frameNo++;
    const pose = frame.getViewerPose(this.renderer.xr.getReferenceSpace());
    if (!pose) { this.stats.tracking = this.frameNo > 30 ? 'lost' : 'starting'; this.emit(); return; }
    this.stats.tracking = pose.emulatedPosition ? 'lost' : 'ok';
    const view = pose.views[0];
    if (this.stats.tracking === 'ok' && this.lock.state !== 'locked' && this.lock.update(this.renderer, view)) {
      this.stats.lock = this.lock.state; this.stats.seenId = this.lock.seenId;
      this.stats.spreadCm = this.lock.quality ? Math.round(this.lock.quality.spreadM * 100) : null;
      if (this.lock.xrFromTwin) { this.overlay.matrix.fromArray(this.lock.xrFromTwin); this.overlay.matrixWorldNeedsUpdate = true; this.overlay.visible = true; }
      this.emit();
    }
    if (this.lock.xrFromTwin && this.frameNo % 15 === 0) {  // the nearest ring, for the HUD
      const m = new THREE.Matrix4().fromArray(this.lock.xrFromTwin), p = view.transform.position;
      let best: { n: number; dist: number } | null = null;
      this.gaps.forEach((gp, i) => { const v = new THREE.Vector3(gp.standAt[0], 0, gp.standAt[1]).applyMatrix4(m), d = Math.hypot(v.x - p.x, v.z - p.z); if (!best || d < best.dist) best = { n: i + 1, dist: d }; });
      this.stats.nearest = best; this.emit();
    }
    this.renderer.render(this.scene, this.cam);
  }
}
