// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
/* Locks a WebXR session onto the twin with a printed anchor marker (plypipe.marker; sheet from `plypipe marker-sheet`).
   Every few frames the camera image (WebXR raw camera access, Android Chrome) is read back, the marker found with
   js-aruco2 (MIT; its 4x4 dictionary numbers markers as OpenCV's DICT_4X4_50 does), its pose solved from the four
   corners (markerPose.ts), and turned into xr_from_twin. The median of the last sightings is the lock, held once
   they agree. Used by the coverage overlay (capture/lib/coverageAr.ts) and AR navigation (walk/ar.ts). */
import { AR } from './vendor/aruco.js';
import { combine, fromPoseQ, markerInCamera, sighting, yawMatrix, type K, type M4 } from './markerPose';

export interface Anchor { id: number; sizeM: number; position: number[]; quaternion: number[]; corners?: number[][]; normal?: number[] }
export type LockState = 'searching' | 'seen' | 'locked';

const EVERY = 6;             // frames between reads (~10 a second at 60 fps)
const KEEP = 15;             // sightings kept
const NEED = 6;              // sightings before a lock
const MAX_SPREAD_M = .06, MAX_SPREAD_DEG = 2.5, MAX_RANGE_M = 4;
const LONG_SIDE = 960;       // the camera image is searched at most this size

export class AnchorLock {
  state: LockState = 'searching';
  xrFromTwin: M4 | null = null;
  seenId: number | null = null;
  quality: { spreadM: number; spreadDeg: number; sightings: number } | null = null;
  private det = new AR.Detector({ dictionaryName: 'ARUCO_4X4_1000' });
  private frameNo = 0; private ss: number[][] = []; private fb: WebGLFramebuffer | null = null; private px: Uint8Array | null = null;
  private byId = new Map<number, Anchor>();
  constructor(anchors: Anchor[]) { for (const a of anchors) this.byId.set(a.id, a); }

  get hasAnchors() { return this.byId.size > 0; }
  reset() { this.ss = []; this.state = 'searching'; this.xrFromTwin = null; this.quality = null; }

  /** Call every XR frame, before rendering, with the three.js renderer and the view (pose.views[0]). True when the
      state or the lock changed. */
  update(renderer: { xr: { getBinding?: () => any }; getContext: () => WebGLRenderingContext | WebGL2RenderingContext; resetState: () => void }, view: any): boolean {
    const binding = renderer.xr.getBinding?.();
    if (++this.frameNo % EVERY || !view?.camera || !binding) return false;
    const img = this.read(binding, renderer.getContext() as WebGL2RenderingContext, view); renderer.resetState(); if (!img) return false;
    const P = view.projectionMatrix as Float32Array, w = view.camera.width, h = view.camera.height, s = img.width / w;
    const k: K = { fx: P[0] * w / 2 * s, fy: P[5] * h / 2 * s, cx: w * (1 - P[8]) / 2 * s, cy: h * (1 + P[9]) / 2 * s };
    const found = this.det.detect(img) as { id: number; corners: { x: number; y: number }[] }[];
    const before = this.state;
    for (const m of found) {
      const a = this.byId.get(m.id); if (!a) continue;
      const cm = markerInCamera(m.corners, k, a.sizeM); if (!cm) continue;
      if (Math.hypot(cm[12], cm[13], cm[14]) > MAX_RANGE_M) continue;           // too far to read well
      this.seenId = m.id;
      const xrCam = Array.from(view.transform.matrix as Float32Array);
      this.ss.push(sightingFor(xrCam, cm, a)); if (this.ss.length > KEEP) this.ss.shift();
      if (this.state === 'searching') this.state = 'seen';
    }
    if (this.ss.length >= NEED) {
      const c = combine(this.ss)!;
      this.quality = { spreadM: c.spreadM, spreadDeg: c.spreadDeg, sightings: this.ss.length };
      if (c.spreadM <= MAX_SPREAD_M && c.spreadDeg <= MAX_SPREAD_DEG) { this.xrFromTwin = yawMatrix(c.s); this.state = 'locked'; }
    }
    return found.length > 0 || before !== this.state;
  }

  /** The camera image, upright and shrunk to LONG_SIDE, as ImageData (js-aruco2 reads RGBA). */
  private read(binding: any, gl: WebGL2RenderingContext, view: any): ImageData | null {
    const cam = view.camera, w = cam.width, h = cam.height;
    let tex: WebGLTexture | null = null; try { tex = binding.getCameraImage(cam); } catch { return null; } if (!tex) return null;
    if (!this.fb) this.fb = gl.createFramebuffer(); if (!this.px || this.px.length !== w * h * 4) this.px = new Uint8Array(w * h * 4);
    const prev = gl.getParameter(gl.FRAMEBUFFER_BINDING);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.fb); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    if (ok) gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, this.px);
    gl.bindFramebuffer(gl.FRAMEBUFFER, prev); if (!ok) return null;
    const step = Math.max(1, Math.ceil(Math.max(w, h) / LONG_SIDE)), W = Math.floor(w / step), H = Math.floor(h / step);
    const out = new ImageData(W, H), d = out.data, src = this.px;
    for (let y = 0; y < H; y++) {                       // GL rows are bottom-up: flip while shrinking
      const sy = h - 1 - y * step;
      for (let x = 0; x < W; x++) { const i = (sy * w + x * step) * 4, o = (y * W + x) * 4; d[o] = src[i]; d[o + 1] = src[i + 1]; d[o + 2] = src[i + 2]; d[o + 3] = 255; }
    }
    return out;
  }
}

function sightingFor(xrFromCamera: M4, cameraFromMarker: M4, a: Anchor): number[] {
  return sighting(xrFromCamera, cameraFromMarker, fromPoseQ(a.position, a.quaternion));
}
