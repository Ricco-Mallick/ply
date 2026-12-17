// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
import * as T from 'three';
import { OccupancyGrid, type SceneManifest } from '../walk/scene';
import { fitFrame, fov, planFloor, roomBounds, roomBuffers, sampleRoom, synthesisePath, wallHeight } from './cloud-room';
import { dust, particles, sprite } from './cloud-shaders';

export async function prepareRoom(m: SceneManifest, base: URL, budget: number, signal: AbortSignal) {
  const levels = m.levels?.length ? m.levels : [{ floorY: m.floorY ?? m.bounds?.min[1] ?? 0, occupancy: m.occupancy }];
  const floors = await Promise.all(levels.map(async level => {
    const grid = level.occupancy ? (await OccupancyGrid.load(base, level.occupancy).catch(() => null))?.grid : null;
    signal.throwIfAborted();
    return planFloor(grid ?? null, m.bounds, level.floorY);
  }));
  const floor = floors.find(f => f.floorY === m.floorY) ?? floors[0];
  const eye = floor.floorY + (m.eyeHeight ?? 1.55);
  const path = m.cameraPath && m.cameraPath.length > 1
    ? m.cameraPath.map(([x, y, z]) => new T.Vector3(x, floors.length === 1 ? eye : y, z))
    : synthesisePath(floor, eye).map(p => new T.Vector3(...p));
  const features = budget <= 25000 ? 1500 : 3500;
  const count = budget - features;
  const buffers = roomBuffers(count);
  for (let first = 0; first < count; first += 15000) {
    await new Promise(resolve => setTimeout(resolve, 0));
    signal.throwIfAborted();
    sampleRoom(floors, buffers, first, Math.min(count, first + 15000));
  }
  return { ...buffers, count, features, path, floors, bounds: roomBounds(floors) };
}

type Room = Awaited<ReturnType<typeof prepareRoom>>;
export type CloudState = {
  progress: number; still: boolean; push: number; burst: number; flash: number;
  target?: { x: number; y: number; z: number; yaw: number };
  refresh?: () => void;
};

const additive = { transparent: true, depthWrite: false, blending: T.AdditiveBlending };
const clamp = (t: number) => Math.max(0, Math.min(1, t));

// Subdivide the path at even world-space intervals so the glow is independent
// of the camera frame rate. Space the wireframes by distance, facing forward.
function trajectory(scene: T.Scene, path: T.Vector3[], radius: number, phone: boolean, dpr: number) {
  const points = [path[0]], wires: T.Vector3[] = [], ends: number[] = [], cameras: number[] = [];
  const size = radius * (phone ? .077 : .048);
  const total = path.reduce((d, p, i) => d + (i ? p.distanceTo(path[i - 1]) : 0), 0);
  const spacing = Math.max(size * 2.4, total / (phone ? 16 : 32));
  let travelled = spacing;
  for (let i = 0; i < path.length; i++) {
    const p = path[i], next = path[i + 1];
    if (next) {
      const length = p.distanceTo(next);
      if (travelled >= spacing && length > .001) {
        let ahead = i + 1;
        while (ahead < path.length - 1 && path[ahead].distanceTo(p) < size * .55) ahead++;
        const dir = path[ahead].clone().sub(p).normalize();
        const side = new T.Vector3(dir.z, 0, -dir.x).normalize();
        const up = new T.Vector3().crossVectors(dir, side);
        const tip = p.clone().addScaledVector(dir, size);
        const corners = [[-1,-1],[1,-1],[1,1],[-1,1]].map(([x,y]) =>
          tip.clone().addScaledVector(side, size * x * .61).addScaledVector(up, size * y * .4));
        corners.forEach((c, j) => wires.push(p, c, c, corners[(j + 1) % 4]));
        travelled = 0;
      }
      travelled += length;
      const steps = Math.min(256, Math.ceil(length * 200 / radius));
      for (let j = 1; j <= steps; j++) points.push(p.clone().lerp(next, j / steps));
    }
    ends.push(points.length);
    cameras.push(wires.length);
  }
  const ink = (color: number) => new T.LineBasicMaterial({ transparent: true, depthWrite: false, color });
  const trace = new T.Line(new T.BufferGeometry().setFromPoints(points), ink(0xff861c));
  const frusta = new T.LineSegments(new T.BufferGeometry().setFromPoints(wires), ink(0xffcb69));
  const glow = new T.Points(trace.geometry, new T.ShaderMaterial({
    ...additive,
    uniforms: { pixel: { value: dpr * (phone ? .7 : 1) }, alpha: { value: 1 } },
    vertexShader: `
      uniform float pixel;
      void main() {
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position,1.);
        gl_PointSize = 17. * pixel;
      }`,
    fragmentShader: `
      uniform float alpha;
      void main() {
        float r = length(gl_PointCoord - .5);
        float a = .4 * exp(-r * 26.) + .063 * (1. - smoothstep(0., .5, r));
        gl_FragColor = vec4(1., .27, .01, a * alpha);
      }`,
  }));
  // The path is a foreground annotation. Keep the fine wireframes distinct
  // even when projected over a dense wall.
  trace.renderOrder = glow.renderOrder = 1;
  frusta.renderOrder = 2;
  scene.add(trace, glow, frusta);
  return (fraction: number, visibility: number) => {
    const frame = fraction * (path.length - 1);
    const index = Math.floor(frame);
    const start = ends[index - 1] ?? 1;
    const end = T.MathUtils.lerp(start, ends[index], frame - index);
    trace.geometry.setDrawRange(0, fraction ? Math.round(end) : 0);
    frusta.geometry.setDrawRange(0, fraction ? cameras[index] : 0);
    frusta.material.opacity = trace.material.opacity = visibility;
    glow.material.uniforms.alpha.value = visibility * (phone ? .56 : .87);
  };
}

export function drawRoom(
  canvas: HTMLCanvasElement, room: Room, state: CloudState, cinematic: boolean,
  report: (progress: number, points: number, frames: number) => void, fail: () => void,
) {
  const renderer = new T.WebGLRenderer({ canvas, alpha: true, powerPreference: 'low-power' });
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(fov, 1, .02, 10000);
  const dpr = Math.min(1.5, devicePixelRatio), phone = room.count <= 25000;
  let raf = 0, disposed = false, observer: ResizeObserver | undefined;

  function dispose() {
    disposed = true;
    observer?.disconnect();
    state.refresh = undefined;
    cancelAnimationFrame(raf);
    document.removeEventListener('visibilitychange', visibility);
    canvas.removeEventListener('webglcontextlost', fail);
    scene.traverse(o => {
      if (o instanceof T.Points || o instanceof T.Line) {
        o.geometry.dispose();
        o.material.dispose();
      }
    });
    renderer.dispose();
    renderer.forceContextLoss();
  }
  function schedule() {
    if (!disposed && !raf && !document.hidden) raf = requestAnimationFrame(tick);
  }
  let last = 0, time = 0, shown = 0, lastReport = -1, reported = -1;
  function visibility() {
    cancelAnimationFrame(raf);
    raf = last = 0;
    schedule();
  }

  const { min, max } = room.bounds;
  const box = new T.Box3(new T.Vector3(...min), new T.Vector3(...max));
  const { center, radius } = box.getBoundingSphere(new T.Sphere());
  const uniforms = {
    time: { value: 0 }, progress: { value: 0 }, burst: { value: 0 }, flash: { value: 0 },
    scan: { value: 0 }, radius: { value: radius }, center: { value: center },
    pixel: { value: dpr }, count: { value: room.count }, distanceToRoom: { value: 1 },
  };
  const geo = new T.BufferGeometry();
  const { features } = room;
  const sweep = new T.LineSegments(new T.BufferGeometry(), new T.LineBasicMaterial({ ...additive, color: 0xffb363 }));
  const destination = new T.Vector3(), orientation = new T.Quaternion();
  let trace: ReturnType<typeof trajectory>;
  try {
    canvas.addEventListener('webglcontextlost', fail);
    renderer.setPixelRatio(dpr);
    geo.setAttribute('position', new T.BufferAttribute(room.positions, 3));
    geo.setAttribute('normal', new T.BufferAttribute(room.normals, 3));
    geo.setAttribute('seed', new T.BufferAttribute(room.seeds, 3));
    const cloud = new T.Points(geo, new T.ShaderMaterial({ ...additive, uniforms, vertexShader: particles, fragmentShader: sprite }));
    const scattering = new T.BufferGeometry();
    const noise = new Float32Array(features * 3);
    for (let i = 0; i < noise.length; i++) noise[i] = (Math.random() + Math.random() + Math.random() - 1.5) * 1.46;
    scattering.setAttribute('position', new T.BufferAttribute(noise, 3));
    const sparks = new T.Points(scattering, new T.ShaderMaterial({ ...additive, uniforms, vertexShader: dust, fragmentShader: sprite }));
    sparks.frustumCulled = cloud.frustumCulled = false;
    scene.add(cloud, sparks, sweep);
    // The scan plane is visible where it cuts the actual outline of each level.
    sweep.geometry.setFromPoints(room.floors.flatMap(f => f.walls.filter(w => w.top === wallHeight).flatMap(w => [
      new T.Vector3(w.x, f.floorY, w.z), new T.Vector3(w.x + w.dx, f.floorY, w.z + w.dz),
    ])));
    trace = trajectory(scene, room.path, radius, phone, dpr);
    observer = new ResizeObserver(schedule);
    observer.observe(canvas);
    state.refresh = schedule;
    document.addEventListener('visibilitychange', visibility);
    schedule();
    return dispose;
  } catch (error) {
    dispose();
    throw error;
  }

  function tick(now: number) {
    raf = 0;
    if (disposed || document.hidden) return;
    const still = state.still;
    if (!still) schedule();
    if (last && now - last < 1000 / 60 - .1) { schedule(); return; }
    const dt = last ? (now - last) / 1000 : 0;
    last = now;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    try {
      if (Math.floor(w * dpr) !== canvas.width || Math.floor(h * dpr) !== canvas.height) renderer.setSize(w, h, false);
      if (!still) time += dt;
      // A fast cached twin still gets a full sequence. A stalled download holds
      // its true progress, then catches up smoothly when the next chunk arrives.
      shown = still || !cinematic ? state.progress : Math.max(shown, Math.min(state.progress, time / 4, shown + dt * .55));
      const p = still ? 1 : shown;
      const frames = clamp((p - .15) / .30), points = Math.floor(room.count * clamp((p - .30) / .46));
      if (shown !== reported && (still || time - lastReport >= .10 || shown === 1)) {
        report(shown, points + features, room.path.length);
        lastReport = time;
        reported = shown;
      }
      const aspect = w / h, portrait = aspect < .94;
      const orbit = still ? 0 : (time - 1 + Math.exp(-time)) * Math.PI / 20;
      const axis = max[0] - min[0] > max[2] - min[2] ? 0 : -Math.PI / 2;
      const yaw = axis + (portrait ? .84 : .29) + (still ? .42 : orbit);
      const pitch = portrait ? .78 : .59;
      const frame = fitFrame(room.bounds, aspect, yaw, pitch,
        cinematic ? (portrait ? .92 : .74) : .91,
        cinematic ? (portrait ? .55 : .76) : .86,
      );
      const push = state.push, target = state.target;
      camera.position.setFromSphericalCoords(frame.distance, Math.PI / 2 - pitch, yaw).add(center);
      camera.lookAt(center);
      if (target && push) {
        camera.position.lerp(destination.set(target.x, target.y, target.z), push);
        // Keep looking into the room through the flash, then align with the viewer.
        camera.quaternion.slerp(orientation.setFromAxisAngle(T.Object3D.DEFAULT_UP, target.yaw), push ** 3);
      }
      camera.fov = fov + (70 - fov) * push;
      const cx = cinematic && !portrait ? .60 : .5, cy = !cinematic ? .48 : portrait ? .34 : .46;
      camera.setViewOffset(w, h,
        w * (.5 - cx + frame.offsetX / 2) * (1 - push),
        h * (.5 - cy - frame.offsetY / 2) * (1 - push), w, h,
      );

      geo.setDrawRange(0, points);
      trace(frames, (1 - clamp(push * 2.8)) * (1 - .16 * clamp((p - .45) / .45)));
      const phase = (time / 4.2 + .19) % 1;
      const scan = T.MathUtils.lerp(phase * (wallHeight + .6) - .3, wallHeight * push, clamp(push * 4));
      sweep.visible = !still && scan > 0 && scan < wallHeight && p > .30;
      sweep.position.y = scan;
      sweep.material.opacity = (.46 + state.flash * .54) * clamp((p - .3) * 4) * clamp(Math.min(scan, wallHeight - scan) * 4);
      sweep.material.color.setRGB(1, .36 + .49 * state.flash, .08 + .62 * state.flash);
      uniforms.time.value = still ? 0 : time;
      uniforms.progress.value = p;
      uniforms.burst.value = state.burst;
      uniforms.flash.value = state.flash;
      uniforms.scan.value = still ? -100 : scan;
      uniforms.distanceToRoom.value = frame.distance;
      renderer.render(scene, camera);
    } catch {
      fail();
    }
  }
}
