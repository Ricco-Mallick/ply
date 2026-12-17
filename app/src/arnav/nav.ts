// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
/* AR navigation, the part that does not care which camera backend runs it:
   line up (aim at a few known spots, or lock onto a printed Ply sheet) -> pick a place (search) -> follow the route.
   The route planner is consumed as a plain function `(from, to) => floor points | null` in twin metres, so it does
   not matter how the planner works inside (lab/places.ts Navigator today, a reworked one tomorrow). */
import * as THREE from 'three';
import { fitFromPoses, fitSimilarity, makeFit, resect, type Fit, type PoseMatch, type V2 } from './align';
import { rankViews, type View } from './views';
import { Backend, LiteBackend, SimBackend, XrBackend, type Mode } from './backends';
import { RouteGraphics } from './graphics';
import { guide, nearestOnRoute, type Guidance } from './guide';
import { lineUpTargets, planLineUp, roomCorners, type GridLike, type PlaceLike, type Target } from './targets';
import { AnchorLock, type Anchor } from '../shared/anchorLock';
import { fitFromMatrix } from '../shared/markerPose';
import { buildIndex, search } from '../lab/index';
import type { SceneManifest } from '../walk/scene';
import type { Stair } from '../walk/levels';
import { floorFromHeight, floorOf, pointHeight, routeFloors, type FloorPoint, type NavFloor } from './floors';

export type Planner = (from: V2, to: V2) => V2[] | null;
export interface NavPlace extends PlaceLike { cat?: string; ai?: { cls?: string; conf: number } }
export interface NavData {
  manifest: SceneManifest; base: URL; floorY: number;
  grid: (GridLike & { blocked(x: number, z: number): boolean }) | null;
  places: NavPlace[]; plan: Planner | null;
  /** nearest point a person fits at, near (x, z); null if none */
  free: ((x: number, z: number) => V2 | null) | null;
  start: V2; startYaw: number;
  /** several floors (manifest levels): each its own grid and planner, joined by the stairs; absent on one floor */
  floors?: NavFloor[]; stairs?: Stair[]; startFloor?: number;
}
export type Phase = 'starting' | 'align' | 'pick' | 'go';
interface Pair { t: Target; ar: V2; y: number; yaw: number }

const NEED = { xr: 3, sim: 3, lite: 3 } as const;

export class ArNav {
  phase: Phase = 'starting'; backend: Backend; error = ''; warning = '';
  ask: Target[] = []; spare: Target[] = []; pairs: Pair[] = []; fit: Fit | null = null; lockedBy: 'points' | 'sheet' | 'photo' | null = null;
  /** lining up with a capture photo (the default when the twin has good ones) or by aiming at floor points */
  lineUp: 'photo' | 'points' = 'points'; views: View[] = []; viewAt = 0; matches: (PoseMatch & { view: View })[] = [];
  lock: AnchorLock | null = null; arFloorY = 0;
  dest: NavPlace | null = null; route: V2[] | null = null; g: Guidance | null = null;
  me: V2 | null = null; meYaw = 0; private gfx: RouteGraphics; private listeners = new Set<() => void>();
  /** several floors: the one the phone is on, the one it was lined up on with the camera's height then, and the route
      with each point's floor (the stairs at their own height) */
  level = 0; private baseLevel = 0; private camY0: number | null = null; private twinRefY = 0; floorRoute: FloorPoint[] | null = null;
  private lastPlan: V2 = [1e9, 1e9]; private lastPlanT = 0; private lastEmit = 0; private index;
  constructor(public mode: Mode, public data: NavData) {
    const anchors: Anchor[] = data.manifest.anchors ?? [];
    this.lock = mode === 'xr' && anchors.length ? new AnchorLock(anchors) : null;
    this.backend = mode === 'xr' ? new XrBackend(!!this.lock) : mode === 'lite' ? new LiteBackend()
      : new SimBackend(data.manifest, data.base, data.floorY, data.start, data.startYaw);
    this.gfx = new RouteGraphics(this.backend.scene);
    this.level = this.baseLevel = data.floors ? data.startFloor ?? 0 : 0;
    this.planTargets();
    // ranked inside the twin's own bounds (the room's points), not the walking grid's box, which can reach into a corridor
    const bb = data.manifest.bounds;
    this.views = rankViews(data.manifest.heldOut ?? [], bb ? { min: [bb.min[0], bb.min[2]], max: [bb.max[0], bb.max[2]] } : this.boxOf()).filter(v => v.score >= 2.5);
    if (this.views.length) this.lineUp = 'photo';
    this.index = buildIndex(data.places.map(p => ({ id: p.id, name: p.name, cat: p.cat, ai: p.ai ? { cls: p.ai.cls } : null })));
  }
  on(f: () => void) { this.listeners.add(f); return () => { this.listeners.delete(f); }; }
  /* ---------- floors ---------- */
  get floors(): NavFloor[] | null { return this.data.floors && this.data.floors.length > 1 ? this.data.floors : null; }
  /** the walking grid under the phone: its floor's, or the twin's only one */
  get grid() { return this.floors ? this.floors[this.level]?.grid ?? null : this.data.grid; }
  private get freeAt() { return this.floors ? this.floors[this.level]?.free ?? null : this.data.free; }
  floorOf(p: NavPlace): number { return this.floors ? floorOf(this.floors, p.p[1]) : 0; }
  get destFloor(): number | null { return this.dest && this.floors ? this.floorOf(this.dest) : null; }
  private planTargets() {
    const here = this.floors ? this.data.places.filter(p => this.floorOf(p) === this.level) : this.data.places;
    const plan = planLineUp(lineUpTargets(this.grid, here, this.mode !== 'lite'), NEED[this.mode]); this.ask = plan.ask; this.spare = plan.spare;
  }
  /** AR height of a twin height: the line-up fixed one pair of them (the floor it was done on, or the sheet's origin). */
  private arY(twinY: number) { return this.arFloorY + (twinY - this.twinRefY); }
  /** After a fit: heights are measured from the floor the person is on now. */
  private anchorFloor(twinRefY: number) {
    this.baseLevel = this.level; this.camY0 = this.backend.pos?.y ?? null; this.twinRefY = twinRefY;
  }
  /** The person says which floor they are on. Before lining up it picks the spots to aim at; after, the phone's
      height is measured from here. */
  setFloor(i: number) {
    const F = this.floors; if (!F || !F[i] || i === this.level) return;
    this.level = i;
    if (this.phase === 'align' && !this.pairs.length) this.planTargets();
    if (this.fit) { this.baseLevel = i; this.camY0 = this.backend.pos?.y ?? null; }  // the AR-to-twin heights stay: tracking holds across floors
    this.lastPlan = [1e9, 1e9]; this.emit();
  }
  emit() { this.listeners.forEach(f => f()); }

  async start(stage: HTMLElement, overlay: HTMLElement) {
    const b = this.backend;
    b.onEnd = () => { this.phase = 'starting'; this.emit(); };
    b.onFrame = t => this.frame(t);
    if (b instanceof XrBackend && this.lock) b.onView = (view, tracked) => this.sheet(view, tracked);
    if (b instanceof SimBackend) b.walkable = p => { const g = this.grid; if (!g) return true; const q = b.secret.toTwin(p); return !g.blocked(q[0], q[1]); };
    if (b instanceof LiteBackend) b.stepped = () => this.keepOnFloor();
    await b.start(stage, overlay);
    this.phase = 'align'; this.emit();
  }
  stop() { this.backend.stop(); }

  /* ---------- line-up ---------- */
  get current(): Target | null { return this.ask[this.pairs.length] ?? null; }
  get canFinish() { return this.mode === 'lite' ? this.pairs.length >= 3 : this.pairs.length >= 2; }
  /** "Here": the user is aiming at the current target. */
  capture() {
    const t = this.current, b = this.backend; if (!t) return;
    if (b.hasHit) { if (!b.hit) { this.warning = 'No floor under the ring yet: move the phone slowly so it can see the floor.'; this.emit(); return; } }
    const ar: V2 = b.hit ? [b.hit.x, b.hit.z] : [b.pos?.x ?? 0, b.pos?.z ?? 0];
    this.pairs.push({ t, ar, y: b.hit?.y ?? b.floorY, yaw: b.yaw }); this.warning = '';
    if (b.hit) { this.gfx.addMark(b.hit.clone(), this.pairs.length); }
    if (this.pairs.length >= this.ask.length) this.finish(); else this.emit();
  }
  /** Can't see this one: swap in a spare. */
  skip() {
    const i = this.pairs.length, s = this.spare.shift(); if (!s) { this.warning = 'No other spots to try. Line up with the ones you can see.'; this.emit(); return; }
    this.spare.push(this.ask[i]); this.ask[i] = s; this.emit();
  }
  undo() { this.pairs.pop(); this.gfx.clearMarks(); this.redrawMarks(); this.emit(); }
  private redrawMarks() { if (!this.backend.hasHit) return; this.pairs.forEach((p, i) => this.gfx.addMark(new THREE.Vector3(p.ar[0], p.y, p.ar[1]), i + 1)); }
  /** Fit phone space to twin space from the pairs so far. */
  finish() {
    const twin = this.pairs.map(p => [p.t.x, p.t.z] as V2);
    if (this.backend instanceof LiteBackend) {
      const g = this.grid, b = this.boxOf();
      const r = resect(this.pairs.map(p => p.yaw), twin, b, g ? (x, z) => !g.blocked(x, z) : undefined);
      if (!r) { this.warning = 'Those three spots do not give a position. Try spots on different sides of you.'; this.pairs = []; this.emit(); return; }
      // twin heading = phone heading + offset, so the turn is -offset; the phone stands where the bearings agree
      const c = Math.cos(-r.offset), n = Math.sin(-r.offset), here = this.backend.at;
      this.fit = makeFit(c, n, r.pos[0] - (c * here[0] - n * here[1]), r.pos[1] - (n * here[0] + c * here[1]), r.residualsDeg.map(e => Math.abs(e)));
      this.anchorFloor(this.floors ? this.floors[this.level].floorY : 0);
      this.warning = r.rms > 6 ? `Your aims disagree by about ${Math.round(r.rms)}°. If the arrows look off, line up again holding the phone upright.` : '';
    } else {
      const pts = this.pairs.map(p => p.ar), f = fitSimilarity(pts, twin, this.pairs.length < 3);
      if (!f) { this.warning = 'Those spots are too close together. Pick spots further apart.'; this.pairs = []; this.gfx.clearMarks(); this.emit(); return; }
      this.fit = f; const ys2 = this.pairs.map(p => p.y).sort((a, b) => a - b); this.arFloorY = ys2[ys2.length >> 1];
      this.anchorFloor(this.floors ? this.floors[this.level].floorY : 0);
      const worst = Math.max(...f.residuals), off = Math.abs(1 - f.scale);
      this.warning = worst > .4 ? `Spot ${f.residuals.indexOf(worst) + 1} looks ${Math.round(worst * 100)} cm off. Undo it and aim again if the line drifts.`
        : off > .12 ? `The room measured ${Math.round(off * 100)}% ${f.scale > 1 ? 'smaller' : 'bigger'} than the twin. Check your aims.` : '';
    }
    this.lockedBy = 'points'; this.phase = this.dest ? 'go' : 'pick'; this.lastPlan = [1e9, 1e9]; this.emit();
  }
  /* ---------- line-up with a photo ---------- */
  get view(): View | null { return this.views[this.viewAt] ?? null; }
  /** the next photo, skipping ones already matched */
  nextView() {
    const n = this.views.length; if (n < 2) return;
    for (let k = 1; k <= n; k++) { const i = (this.viewAt + k) % n; if (!this.matches.some(m => m.view === this.views[i]) || k === n) { this.viewAt = i; break; } }
    this.warning = ''; this.emit();
  }
  usePoints() { this.lineUp = 'points'; this.warning = ''; this.emit(); }
  usePhoto() { if (this.views.length) { this.lineUp = 'photo'; this.warning = ''; this.emit(); } }
  /** "It matches": the live picture sits on the photo, so the phone stands where the photo was taken, facing its way. */
  matchPhoto(adj: { dYaw?: number; forward?: number } = {}) {
    const v = this.view, b = this.backend; if (!v) return;
    if (!b.pos || b.tracking === 'lost') { this.warning = 'The phone has lost track of the room. Move it slowly until the camera settles, then match again.'; this.emit(); return; }
    const ar: V2 = b instanceof LiteBackend ? b.at : [b.pos.x, b.pos.z];
    // the person dragged the photo `dYaw` to the right to fit it (the phone looks that much left of the photo) and
    // enlarged it to fit (the phone stands `forward` metres ahead of where the photo was taken)
    const dYaw = adj.dYaw ?? 0, fw = adj.forward ?? 0, twin: V2 = [v.x - Math.sin(v.yaw) * fw, v.z - Math.cos(v.yaw) * fw];
    this.matches = this.matches.filter(m => m.view !== v).concat({ ar, arYaw: b.yaw - dYaw, twin, twinYaw: v.yaw, view: v });
    const f = fitFromPoses(this.matches); if (!f) return;
    this.fit = f; this.lockedBy = 'photo';
    // the floor: under the ring if it points at the floor now, else the tracker's own floor
    const hit = b.hit, drop = hit && b.pos ? b.pos.y - hit.y : 0;
    this.arFloorY = this.mode === 'xr' && hit && drop > .8 && drop < 2.2 ? hit.y : b.floorY;
    this.anchorFloor(this.floors ? this.floors[this.level].floorY : 0);
    const worst = Math.max(...f.residuals);
    this.warning = this.matches.length > 1 && (worst > .5 || f.turnDeg > 8)
      ? `The two photos disagree by ${Math.round(worst * 100)} cm and ${Math.round(f.turnDeg)}°. Match the newest one again, standing exactly where it was taken.` : '';
    this.phase = this.dest ? 'go' : 'pick'; this.lastPlan = [1e9, 1e9]; this.emit();
  }
  /** After lining up: match one more photo to check and tighten the fit, keeping the first. */
  checkWithPhoto() { if (this.views.length < 2) return; this.lineUp = 'photo'; this.nextView(); this.phase = 'align'; this.emit(); }

  realign() { this.matches = []; this.lineUp = this.views.length ? 'photo' : 'points'; this.pairs = []; this.fit = null; this.floorRoute = null; this.camY0 = null; this.lockedBy = null; this.lock?.reset(); this.gfx.clearMarks(); this.gfx.setRoute([]); this.gfx.setDestination(null); this.phase = 'align'; this.emit(); }
  private boxOf(): { min: V2; max: V2 } {
    const g = this.grid; if (g) { const m = g.meta; return { min: [m.origin[0], m.origin[1]], max: [m.origin[0] + m.width * m.cell, m.origin[1] + m.height * m.cell] }; }
    const b = this.data.manifest.bounds; return b ? { min: [b.min[0], b.min[2]], max: [b.max[0], b.max[2]] } : { min: [-10, -10], max: [10, 10] };
  }
  /** World AR with printed sheets: a steady sighting replaces the aimed spots. */
  private sheet(view: any, tracked: boolean) {
    if (!this.lock || !tracked || this.phase !== 'align' || !(this.backend instanceof XrBackend)) return;
    if (!this.lock.update(this.backend.renderer, view)) return;
    if (this.lock.xrFromTwin) {
      const f = fitFromMatrix(this.lock.xrFromTwin); this.fit = makeFit(f.toTwin([1, 0])[0] - f.toTwin([0, 0])[0], f.toTwin([1, 0])[1] - f.toTwin([0, 0])[1], f.toTwin([0, 0])[0], f.toTwin([0, 0])[1]);
      this.arFloorY = this.lock.xrFromTwin[13]; this.anchorFloor(0); this.lockedBy = 'sheet'; this.warning = ''; this.phase = this.dest ? 'go' : 'pick';
    }
    this.emit();
  }

  /* ---------- where to ---------- */
  find(q: string, limit = 8): NavPlace[] {
    const byId = new Map(this.data.places.map(p => [p.id, p]));
    return search(this.index, q, { limit }).map(h => byId.get(h.id)!).filter(Boolean);
  }
  go(p: NavPlace) { this.dest = p; this.lastPlan = [1e9, 1e9]; this.phase = this.fit ? 'go' : 'align'; this.emit(); }
  stopRoute() { this.dest = null; this.route = null; this.floorRoute = null; this.gfx.setRoute([]); this.gfx.setDestination(null); this.phase = 'pick'; this.emit(); }

  /* ---------- every frame ---------- */
  /** the phone's heading in twin terms */
  private twinYaw(arYaw: number) { const f = this.fit; return f ? arYaw - Math.atan2(f.n, f.c) : arYaw; }
  private frame(t: number) {
    const b = this.backend, f = this.fit;
    if (f && b.pos) { this.me = f.toTwin([b.pos.x, b.pos.z]); this.meYaw = this.twinYaw(b.yaw); }
    const F = this.floors;
    if (F && f && b.pos && this.camY0 !== null && this.mode === 'xr') {  // world AR knows the phone's height: up or down a floor
      const l = floorFromHeight(F, this.baseLevel, this.camY0, b.pos.y, this.level);
      if (l !== this.level) { this.level = l; this.lastPlan = [1e9, 1e9]; }
    }
    if (F && this.phase === 'go' && f && this.me && this.dest) {
      const moved = Math.hypot(this.me[0] - this.lastPlan[0], this.me[1] - this.lastPlan[1]);
      if (moved > .3 || t - this.lastPlanT > 1.5) {
        this.lastPlan = this.me; this.lastPlanT = t;
        const to = this.floorOf(this.dest), r = routeFloors(F, this.data.stairs ?? [], { level: this.level, at: this.me }, { level: to, at: [this.dest.p[0], this.dest.p[2]] });
        this.floorRoute = r ? [{ x: this.me[0], z: this.me[1], level: this.level }, ...r.slice(1)] : null;
        this.route = this.floorRoute ? this.floorRoute.map(p => [p.x, p.z] as V2) : null;
        const toAr = (p: FloorPoint) => { const a = f.toAr([p.x, p.z]); return new THREE.Vector3(a[0], this.arY(pointHeight(F, p)), a[1]); };
        this.gfx.setRoute(this.floorRoute ? this.floorRoute.map(toAr) : []);
        const end: FloorPoint = this.floorRoute?.[this.floorRoute.length - 1] ?? { x: this.dest.p[0], z: this.dest.p[2], level: to };
        this.g = guide(this.route, this.meYaw, this.dest.name);
        const other = to !== this.level ? ` · ${F[to]?.name ?? 'another floor'}` : '';
        this.gfx.setDestination(toAr(end), this.dest.name, this.g.arrived && !other ? 'You are here' : `${this.g.left.toFixed(1)} m${other}`);
      } else if (this.route) this.g = guide([this.me, ...this.route.slice(1)], this.meYaw, this.dest.name);
    }
    if (!F && this.phase === 'go' && f && this.me && this.dest && this.data.plan) {
      const moved = Math.hypot(this.me[0] - this.lastPlan[0], this.me[1] - this.lastPlan[1]);
      if (moved > .3 || t - this.lastPlanT > 1.5) {
        this.lastPlan = this.me; this.lastPlanT = t;
        const r = this.data.plan(this.me, [this.dest.p[0], this.dest.p[2]]); this.route = r ? [this.me, ...r.slice(1)] : null;
        const toAr = (q: V2) => { const a = f.toAr(q); return new THREE.Vector3(a[0], this.arFloorY, a[1]); };
        this.gfx.setRoute(this.route ? this.route.map(toAr) : []);
        const end = this.route?.[this.route.length - 1] ?? [this.dest.p[0], this.dest.p[2]];
        this.g = guide(this.route, this.meYaw, this.dest.name);
        this.gfx.setDestination(toAr(end), this.dest.name, this.g.arrived ? 'You are here' : `${this.g.left.toFixed(1)} m`);
      } else if (this.route) this.g = guide([this.me, ...this.route.slice(1)], this.meYaw, this.dest.name);
    }
    this.gfx.setReticle(this.phase === 'align' && b.hasHit ? b.hit : null);
    this.gfx.tick(t);
    if (t - this.lastEmit > .1) { this.lastEmit = t; this.emit(); }
  }
  /** Compass AR walks by counting steps: keep the estimate on walkable floor, and pull it onto the route, which is
      where a person following arrows actually is (map matching, as indoor navigation apps do with step counters). */
  private keepOnFloor() {
    const b = this.backend as LiteBackend, f = this.fit; if (!f) return;
    let q = f.toTwin(b.at);
    if (this.route && this.route.length > 1) { const n = nearestOnRoute(q, this.route); if (n.d < 1.5) q = [q[0] + (n.at[0] - q[0]) * .5, q[1] + (n.at[1] - q[1]) * .5]; }
    if (this.grid?.blocked(q[0], q[1])) { const s = this.freeAt?.(q[0], q[1]); if (s) q = s; }
    b.setPosition(f.toAr(q));
  }

  /** For the mini-map: the room's outline corners (twin). */
  corners(): V2[] { const g = this.grid; return g ? roomCorners(g) : []; }
}
