// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
/* Three ways to put the route over a camera view. Each gives the same thing to nav.ts: a three.js scene to draw in
   (the phone's own space, metres, +y up, floor at `floorY`), where the camera is and which way it looks, and, where
   it can, the floor point under the screen's centre ring.

   - XrBackend, "World AR": WebXR immersive-ar (Android Chrome with Google Play Services for AR). ARCore tracks the phone
     in 6 degrees of freedom, so lines stay glued to the floor as you walk. hit-test gives the floor point; camera-access
     (when the twin has printed anchor sheets) lets shared/anchorLock.ts lock onto one.
   - LiteBackend, "Compass AR": every other phone, iPhone Safari included (Safari has no WebXR AR). The rear camera via
     getUserMedia, the phone's turn from the gyro (deviceorientation), and its position from the line-up (resection)
     moved on by counting steps (devicemotion). Turning is exact; walking is approximate, and nav.ts keeps it on
     the walkable floor and pulls it onto the route.
   - SimBackend, "Rehearsal": no camera and no room needed. The twin itself stands in for the camera image, placed in a
     hidden, deliberately skewed frame (turned, moved and 4% off in scale), so line-up and routing run exactly as on site.
     Drag to look, the stick or WASD to walk. */
import * as THREE from 'three';
import { SparkRenderer, SplatMesh } from '@sparkjsdev/spark';
import type { SceneManifest } from '../walk/scene';
import { arFromTwinMatrix, makeFit, type Fit, type V2 } from './align';

export type Mode = 'xr' | 'lite' | 'sim';
export interface Caps { xr: boolean; camera: boolean; motion: boolean; secure: boolean; ios: boolean }

export async function capabilities(): Promise<Caps> {
  const nav = navigator as any;
  let xr = false; try { xr = !!(await nav.xr?.isSessionSupported?.('immersive-ar')); } catch { xr = false; }
  return { xr, camera: !!nav.mediaDevices?.getUserMedia, motion: 'DeviceOrientationEvent' in window, secure: isSecureContext,
    ios: /iP(hone|ad|od)/.test(navigator.userAgent) || (navigator.userAgent.includes('Mac') && navigator.maxTouchPoints > 1) };
}

const yawOf = (q: THREE.Quaternion) => { const f = new THREE.Vector3(0, 0, -1).applyQuaternion(q); return Math.atan2(-f.x, -f.z); };

export abstract class Backend {
  abstract readonly mode: Mode;
  scene = new THREE.Scene(); renderer!: THREE.WebGLRenderer; camera = new THREE.PerspectiveCamera(60, 1, .03, 200);
  /** camera position and heading in phone space, or null while tracking is lost */
  pos: THREE.Vector3 | null = null; yaw = 0;
  /** floor point under the centre ring (World AR and Rehearsal), phone space */
  hit: THREE.Vector3 | null = null;
  floorY = 0; tracking: 'ok' | 'limited' | 'lost' = 'lost';
  /** how much the camera sees top to bottom (radians), for laying a photo over the live picture at the same size */
  fovY = 60 * Math.PI / 180;
  onFrame: ((t: number) => void) | null = null; onEnd: (() => void) | null = null;
  abstract start(stage: HTMLElement, overlay: HTMLElement): Promise<void>;
  abstract stop(): void;
  /** Compass AR only: where the phone is, after line-up or when nav.ts keeps it on the floor. */
  setPosition(_p: V2) {}
  get hasHit() { return this.mode !== 'lite'; }
}

/* ---------- World AR ---------- */
export class XrBackend extends Backend {
  readonly mode = 'xr' as const;
  session: any = null; private hitSource: any = null;
  /** called with each XR view before rendering (the anchor lock reads the camera image here) */
  onView: ((view: any, tracked: boolean) => void) | null = null;
  constructor(private wantsCamera = false) { super(); }
  async start(_stage: HTMLElement, overlay: HTMLElement) {
    const xr = (navigator as any).xr;
    this.session = await xr.requestSession('immersive-ar', { requiredFeatures: ['local-floor', 'hit-test'],
      optionalFeatures: ['dom-overlay', ...(this.wantsCamera ? ['camera-access'] : [])], domOverlay: { root: overlay } });
    this.renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true }); this.renderer.xr.enabled = true; this.renderer.xr.setReferenceSpaceType('local-floor');
    await this.renderer.xr.setSession(this.session);
    const viewer = await this.session.requestReferenceSpace('viewer'); this.hitSource = await this.session.requestHitTestSource({ space: viewer });
    this.session.addEventListener('end', () => { this.renderer.setAnimationLoop(null); this.renderer.dispose(); this.session = null; this.onEnd?.(); });
    this.renderer.setAnimationLoop((t: number, frame: any) => {
      if (!frame) return; const ref = this.renderer.xr.getReferenceSpace();
      const hits = frame.getHitTestResults(this.hitSource); this.hit = null;
      if (hits.length) { const m = hits[0].getPose(ref)?.transform.matrix; if (m) this.hit = new THREE.Vector3(m[12], m[13], m[14]); }
      const pose = frame.getViewerPose(ref);
      if (pose) {
        const p = pose.transform.position, o = pose.transform.orientation;
        this.pos = new THREE.Vector3(p.x, p.y, p.z); this.yaw = yawOf(new THREE.Quaternion(o.x, o.y, o.z, o.w));
        this.tracking = pose.emulatedPosition ? 'limited' : 'ok'; this.onView?.(pose.views[0], !pose.emulatedPosition);
        const P = pose.views[0]?.projectionMatrix; if (P && P[5] > 0) this.fovY = 2 * Math.atan(1 / P[5]);
      } else this.tracking = 'lost';
      this.onFrame?.(t / 1000);
      this.renderer.render(this.scene, this.camera);
    });
  }
  stop() { try { this.session?.end(); } catch { /* already ended */ } }
}

/* ---------- Compass AR ---------- */
/** The device's turn as a camera quaternion (screen = camera, looking out of the back), from deviceorientation's
    alpha/beta/gamma (W3C: intrinsic Z-X'-Y'') and the screen's angle. World frame: +y up, heading zero arbitrary. */
export function deviceQuaternion(alpha: number, beta: number, gamma: number, screen: number, out = new THREE.Quaternion()) {
  const d = Math.PI / 180, e = new THREE.Euler(beta * d, alpha * d, -gamma * d, 'YXZ');
  out.setFromEuler(e);
  out.multiply(new THREE.Quaternion(-Math.SQRT1_2, 0, 0, Math.SQRT1_2));             // the camera looks out of the back, not down
  out.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), -screen * d)); // landscape
  return out;
}

export class LiteBackend extends Backend {
  readonly mode = 'lite' as const;
  video!: HTMLVideoElement; private stream: MediaStream | null = null; private raf = 0; private q = new THREE.Quaternion();
  private orient: { a: number; b: number; g: number } | null = null; private off: (() => void)[] = [];
  /** metres per step; set from the user's height if we ever ask it */
  stride = .68; steps = 0; eye = 1.4;
  private acc = { lp: 9.81, last: 0, up: false };
  private here: V2 = [0, 0];
  async start(stage: HTMLElement) {
    // iOS asks for motion only from inside the tap: request it before anything is awaited
    const DO = (window as any).DeviceOrientationEvent, DM = (window as any).DeviceMotionEvent;
    const asks: Promise<unknown>[] = [];
    if (typeof DO?.requestPermission === 'function') asks.push(DO.requestPermission());
    if (typeof DM?.requestPermission === 'function') asks.push(DM.requestPermission());
    const cam = navigator.mediaDevices.getUserMedia({ audio: false, video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 }, height: { ideal: 720 } } });
    const perms = await Promise.all(asks).catch(() => ['denied']);
    if (perms.some(p => p !== 'granted')) { cam.then(s => s.getTracks().forEach(t => t.stop())).catch(() => {}); throw new Error('Motion and orientation access was declined. Allow it in Safari settings, then try again.'); }
    this.stream = await cam;
    this.video = document.createElement('video'); this.video.className = 'an-video'; this.video.playsInline = true; this.video.muted = true; this.video.srcObject = this.stream;
    stage.appendChild(this.video); await this.video.play();
    this.renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true }); this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.domElement.className = 'an-canvas'; stage.appendChild(this.renderer.domElement);
    const onO = (e: DeviceOrientationEvent) => { if (e.alpha != null) this.orient = { a: e.alpha, b: e.beta ?? 0, g: e.gamma ?? 0 }; };
    const onM = (e: DeviceMotionEvent) => this.motion(e);
    addEventListener('deviceorientation', onO); addEventListener('devicemotion', onM);
    const onR = () => this.resize(); addEventListener('resize', onR);
    this.off.push(() => removeEventListener('deviceorientation', onO), () => removeEventListener('devicemotion', onM), () => removeEventListener('resize', onR));
    this.resize(); this.pos = new THREE.Vector3(0, this.eye, 0);
    const loop = (t: number) => {
      this.raf = requestAnimationFrame(loop);
      if (this.orient) {
        deviceQuaternion(this.orient.a, this.orient.b, this.orient.g, screenAngle(), this.q); this.camera.quaternion.copy(this.q);
        this.yaw = yawOf(this.q); this.tracking = 'limited';
      }
      this.camera.position.set(this.here[0], this.floorY + this.eye, this.here[1]); this.pos = this.camera.position.clone();
      this.onFrame?.(t / 1000); this.renderer.render(this.scene, this.camera);
    };
    this.raf = requestAnimationFrame(loop);
  }
  /** Field of view to match the video as it is shown (object-fit: cover). Phone main cameras see about 65 degrees
      across their long side; that is the one guess here, and a few degrees off only stretches the lines a little. */
  private resize() {
    const w = innerWidth, h = innerHeight; this.renderer.setSize(w, h); this.camera.aspect = w / h;
    const vw = this.video.videoWidth || 1280, vh = this.video.videoHeight || 720, f = Math.max(vw, vh) / 2 / Math.tan(32.5 * Math.PI / 180);
    const k = Math.max(w / vw, h / vh); this.camera.fov = 2 * Math.atan(h / 2 / (f * k)) * 180 / Math.PI; this.camera.updateProjectionMatrix();
    this.fovY = this.camera.fov * Math.PI / 180;
  }
  /** Step counting: a step is a peak of the (gravity-included) acceleration's size, at most ~3 a second. */
  private motion(e: DeviceMotionEvent) {
    const a = e.accelerationIncludingGravity; if (!a || a.x == null) return;
    const m = Math.hypot(a.x, a.y ?? 0, a.z ?? 0), s = this.acc; s.lp += (m - s.lp) * .2;
    const now = performance.now();
    if (!s.up && s.lp > 10.9) { s.up = true; if (now - s.last > 330) { s.last = now; this.steps++; this.step(); } }
    else if (s.up && s.lp < 9.9) s.up = false;
  }
  private step() { this.here = [this.here[0] - Math.sin(this.yaw) * this.stride, this.here[1] - Math.cos(this.yaw) * this.stride]; this.stepped?.(); }
  /** nav.ts listens so it can keep the walker on the floor and on the route */
  stepped: (() => void) | null = null;
  get at(): V2 { return this.here; }
  setPosition(p: V2) { this.here = [p[0], p[1]]; }
  stop() {
    cancelAnimationFrame(this.raf); this.off.forEach(f => f()); this.off = [];
    this.stream?.getTracks().forEach(t => t.stop()); this.video?.remove(); this.renderer?.domElement.remove(); this.renderer?.dispose(); this.onEnd?.();
  }
}
function screenAngle() { return (screen.orientation?.angle ?? (window as any).orientation ?? 0) as number; }

/* ---------- Rehearsal ---------- */
export class SimBackend extends Backend {
  readonly mode = 'sim' as const;
  /** the hidden truth: twin = secret(phone). Line-up should find (about) this. */
  secret: Fit; private raf = 0; private splat: SplatMesh | null = null; private off: (() => void)[] = [];
  look = { yaw: 0, pitch: -.35 }; here: V2 = [0, 0]; eye = 1.45; move: V2 = [0, 0]; private keys = new Set<string>();
  /** walkable(x, z) in phone space, set by nav.ts from the twin's grid */
  walkable: (p: V2) => boolean = () => true;
  progress = 0; loaded = false;
  constructor(private manifest: SceneManifest, private base: URL, private twinFloorY: number, start: V2, startYaw: number) {
    super();
    const th = (40 + Math.random() * 280) * Math.PI / 180, s = 1.04;  // the twin reads 4% big, as an uncorrected capture can
    this.secret = makeFit(Math.cos(th) * s, Math.sin(th) * s, 1.7, -2.3);   // and the phone's origin is not the twin's
    this.here = this.secret.toAr(start); this.look.yaw = startYaw + th;  // twin heading = phone heading - th
  }
  async start(stage: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance' }); this.renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
    this.renderer.domElement.className = 'an-canvas sim'; stage.appendChild(this.renderer.domElement);
    this.scene.background = new THREE.Color('#0b0f18'); this.camera.fov = 62; this.fovY = 62 * Math.PI / 180; this.camera.rotation.order = 'YXZ';
    this.scene.add(new SparkRenderer({ renderer: this.renderer }));
    const m = this.manifest, holder = new THREE.Group();
    holder.matrixAutoUpdate = false; holder.matrix.fromArray(arFromTwinMatrix(this.secret, this.twinFloorY, 0)); this.scene.add(holder);
    this.splat = new SplatMesh({ url: new URL(m.splat, this.base).href, onProgress: (e: ProgressEvent) => { if (e.lengthComputable) this.progress = e.loaded / e.total; } });
    if (m.splatQuaternion) this.splat.quaternion.set(...m.splatQuaternion);
    if (m.splatPosition) this.splat.position.set(...m.splatPosition);
    holder.add(this.splat); this.splat.initialized.then(() => { this.loaded = true; this.progress = 1; }).catch(() => { this.progress = -1; });
    const resize = () => { this.renderer.setSize(innerWidth, innerHeight); this.camera.aspect = innerWidth / innerHeight; this.camera.updateProjectionMatrix(); };
    resize();
    const el = this.renderer.domElement; let drag: { x: number; y: number } | null = null;
    const down = (e: PointerEvent) => { drag = { x: e.clientX, y: e.clientY }; el.setPointerCapture(e.pointerId); };
    const mv = (e: PointerEvent) => { if (!drag) return; this.look.yaw += (e.clientX - drag.x) * .005; this.look.pitch = Math.max(-1.3, Math.min(1.1, this.look.pitch + (e.clientY - drag.y) * .004)); drag = { x: e.clientX, y: e.clientY }; };
    const up = () => { drag = null; };
    const kd = (e: KeyboardEvent) => { if (!(e.target instanceof HTMLInputElement)) this.keys.add(e.code); }, ku = (e: KeyboardEvent) => this.keys.delete(e.code);
    el.addEventListener('pointerdown', down); el.addEventListener('pointermove', mv); el.addEventListener('pointerup', up);
    addEventListener('keydown', kd); addEventListener('keyup', ku); addEventListener('resize', resize);
    this.off.push(() => { removeEventListener('keydown', kd); removeEventListener('keyup', ku); removeEventListener('resize', resize); });
    let last = performance.now();
    const loop = (now: number) => {
      this.raf = requestAnimationFrame(loop); const dt = Math.min(.05, (now - last) / 1000); last = now;
      // the stick (move: x right, y forward) plus WASD / arrows; a gentle walking pace
      let f = this.move[1], r = this.move[0];
      if (this.keys.has('KeyW') || this.keys.has('ArrowUp')) f += 1; if (this.keys.has('KeyS') || this.keys.has('ArrowDown')) f -= 1;
      if (this.keys.has('KeyD')) r += 1; if (this.keys.has('KeyA')) r -= 1;
      if (this.keys.has('ArrowLeft')) this.look.yaw += dt * 1.6; if (this.keys.has('ArrowRight')) this.look.yaw -= dt * 1.6;
      if (f || r) {
        const sp = 1.3 * dt, y = this.look.yaw, nx = this.here[0] + (-Math.sin(y) * f + Math.cos(y) * r) * sp, nz = this.here[1] + (-Math.cos(y) * f - Math.sin(y) * r) * sp;
        if (this.walkable([nx, nz])) this.here = [nx, nz]; else if (this.walkable([nx, this.here[1]])) this.here = [nx, this.here[1]]; else if (this.walkable([this.here[0], nz])) this.here = [this.here[0], nz];
      }
      this.camera.position.set(this.here[0], this.eye, this.here[1]); this.camera.rotation.set(this.look.pitch, this.look.yaw, 0);
      this.pos = this.camera.position.clone(); this.yaw = this.look.yaw; this.tracking = 'ok';
      // the floor under the centre ring
      const dir = new THREE.Vector3(0, 0, -1).applyQuaternion(this.camera.quaternion); this.hit = null;
      if (dir.y < -.05) { const k = -this.eye / dir.y; if (k < 10) this.hit = new THREE.Vector3(this.here[0] + dir.x * k, 0, this.here[1] + dir.z * k); }
      this.onFrame?.(now / 1000); this.renderer.render(this.scene, this.camera);
    };
    this.raf = requestAnimationFrame(loop);
  }
  stop() { cancelAnimationFrame(this.raf); this.off.forEach(f => f()); this.off = []; this.splat?.dispose(); this.renderer?.domElement.remove(); this.renderer?.dispose(); this.onEnd?.(); }
}
