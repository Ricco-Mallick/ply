// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
import * as T from 'three';
import { OccupancyGrid, type SceneManifest } from '../walk/scene';

const random = Math.random;
const pick = (a: number[]) => a[Math.floor(random() * a.length)];

export async function sampleRoom(m: SceneManifest, base: URL, count: number, signal: AbortSignal) {
  const levels = m.levels?.length ? m.levels : [{ floorY: m.floorY ?? m.bounds?.min[1] ?? 0, occupancy: m.occupancy }];
  const positions = new Float32Array(count * 3),
    seeds = new Float32Array(count * 3);
  const min = m.bounds?.min ?? [-4, 0, -3],
    max = m.bounds?.max ?? [4, 3, 3];
  for (const [index, level] of levels.entries()) {
    const grid = level.occupancy ? (await OccupancyGrid.load(base, level.occupancy).catch(() => null))?.grid : null;
    signal.throwIfAborted();
    const free: number[] = [],
      faces: number[] = [];
    if (grid) {
      const { width, height } = grid.meta;
      // Encode four possible faces per free pixel, including the outer perimeter.
      for (let i = 0; i < grid.data.length; i++) {
        if (grid.data[i]) continue;
        free.push(i);
        if (!(i % width) || grid.data[i - 1]) faces.push(i * 4);
        if (i % width === width - 1 || grid.data[i + 1]) faces.push(i * 4 + 1);
        if (i < width || grid.data[i - width]) faces.push(i * 4 + 2);
        if (i >= width * (height - 1) || grid.data[i + width]) faces.push(i * 4 + 3);
      }
    }
    for (let i = index; i < count; i += levels.length) {
      if ((i - index) % (16000 * levels.length) === 0) {
        await new Promise((resolve) => setTimeout(resolve, 0));
        signal.throwIfAborted();
      }
      const wall = random() < 0.72;
      const h = wall ? random() : random() < 0.17 ? 1 : 0;
      const face = wall ? (faces.length ? pick(faces) : Math.floor(random() * 4)) : -1;
      const side = face % 4;
      const u = wall && side < 2 ? side : random(),
        v = side >= 2 ? side - 2 : random();
      let x = min[0] + u * (max[0] - min[0]),
        z = min[2] + v * (max[2] - min[2]);
      if (grid && free.length) {
        const { origin, cell, width } = grid.meta;
        const k = wall ? face >> 2 : pick(free);
        x = origin[0] + ((k % width) + u) * cell;
        z = origin[1] + (Math.floor(k / width) + v) * cell;
      }
      positions.set([x, level.floorY + h * 2.8, z], i * 3);
      seeds.set([random(), h, !wall && h ? 0.23 : 1], i * 3);
    }
  }
  return { positions, seeds };
}

// Bucket the settled positions back-to-front. Additive blending allows reuse between small orbit steps.
function depthOrder(geometry: T.BufferGeometry, p: Float32Array, center: T.Vector3, radius: number) {
  const bins = new Uint32Array(256),
    keys = new Uint8Array(p.length / 3);
  const order = new T.BufferAttribute(new Uint32Array(keys.length), 1);
  geometry.setIndex(order);
  return (dir: T.Vector3) => {
    bins.fill(0);
    const offset = 128 - (center.dot(dir) * 127) / radius;
    for (let i = 0; i < keys.length; i++) {
      const j = i * 3;
      keys[i] = offset + ((p[j] * dir.x + p[j + 1] * dir.y + p[j + 2] * dir.z) * 127) / radius;
      bins[keys[i]]++;
    }
    let start = 0;
    for (let i = 0; i < 256; i++) {
      const size = bins[i];
      bins[i] = start;
      start += size;
    }
    for (let i = 0; i < keys.length; i++) order.array[bins[keys[i]]++] = i;
    order.needsUpdate = true;
  };
}

export function drawRoom(
  canvas: HTMLCanvasElement,
  room: Awaited<ReturnType<typeof sampleRoom>>,
  path: number[][],
  state: { progress: number; burst: number; refresh?: () => void },
  still: boolean,
  fail: () => void,
) {
  const renderer = new T.WebGLRenderer({ canvas, alpha: true, powerPreference: 'low-power' });
  const scene = new T.Scene(),
    camera = new T.PerspectiveCamera(42, 1, 0.01, 10000);
  let raf = 0;
  let observer: ResizeObserver | undefined;
  function dispose() {
    observer?.disconnect();
    state.refresh = undefined;
    cancelAnimationFrame(raf);
    canvas.removeEventListener('webglcontextlost', fail);
    scene.traverse((o) => {
      if (o instanceof T.Points || o instanceof T.Line) {
        o.geometry.dispose();
        o.material.dispose();
      }
    });
    renderer.dispose();
    renderer.forceContextLoss();
  }
  try {
    canvas.addEventListener('webglcontextlost', fail);
    renderer.setPixelRatio(Math.min(1.5, devicePixelRatio));
    const geo = new T.BufferGeometry();
    geo.setAttribute('position', new T.BufferAttribute(room.positions, 3));
    geo.setAttribute('seed', new T.BufferAttribute(room.seeds, 3));
    const box = new T.Box3().setFromBufferAttribute(geo.getAttribute('position') as T.BufferAttribute);
    const { center, radius } = box.getBoundingSphere(new T.Sphere());
    const sort = depthOrder(geo, room.positions, center, radius);
    const uniforms = {
      time: { value: 0 },
      settled: { value: 0 },
      burst: { value: 0 },
      scan: { value: 0 },
      radius: { value: radius },
      center: { value: center },
      pixel: { value: 1 },
    };
    const material = new T.ShaderMaterial({
      uniforms,
      transparent: true,
      depthWrite: false,
      blending: T.AdditiveBlending,
      vertexShader: `
        attribute vec3 seed;
        uniform float time, settled, burst, scan, radius, pixel;
        uniform vec3 center;
        varying vec4 tint;
        void main(){
          float s=seed.x, h=seed.y;
          float lock=smoothstep(s-.24,s,settled);
          vec3 drift=sin(vec3(1253.,748.,391.)*s);
          vec3 pos=position+radius*drift*(1.-lock)+burst*(position-center+drift*radius);
          vec4 view=modelViewMatrix*vec4(pos,1.);
          float light=exp(-abs(position.y-scan)*32./radius);
          vec3 col=mix(vec3(.169,.294,.847),vec3(1.,.42,0.),smoothstep(.05,.58,h));
          col=mix(col,vec3(1.,.85,.45),smoothstep(.58,1.,h));
          tint=vec4(col+light*.68+burst*.6,seed.z*(.06+.52*lock)*(.78+.22*sin(time*2.+s*70.))*(1.-burst));
          gl_Position=projectionMatrix*view;
          gl_PointSize=clamp(pixel*(.55+s+light+burst)*radius/max(.01,-view.z),1.,9.);
        }`,
      fragmentShader: `
        varying vec4 tint;
        void main(){float r=length(gl_PointCoord-.5); gl_FragColor=vec4(tint.rgb,tint.a*(1.-smoothstep(.08,.5,r)));}`,
    });
    scene.add(new T.Points(geo, material));
    const frames = path.map((p) => new T.Vector3(...p));
    const wires: T.Vector3[] = [],
      ends: number[] = [];
    let distance = 0.5;
    frames.forEach((p, i) => {
      if (i) distance += p.distanceTo(frames[i - 1]);
      if (distance >= 0.5) {
        distance = 0;
        const q = new T.Quaternion().setFromUnitVectors(
          new T.Vector3(0, 0, 1),
          new T.Vector3().subVectors(center, p).normalize(),
        );
        const corners = [
          [-1, -1],
          [1, -1],
          [1, 1],
          [-1, 1],
        ].map(([x, y]) => new T.Vector3(x * 0.09, y * 0.06, 0.15).applyQuaternion(q).add(p));
        corners.forEach((c, j) => wires.push(p, c, c, corners[(j + 1) % 4]));
      }
      ends.push(wires.length);
    });
    const ink = (opacity: number) =>
      new T.LineBasicMaterial({
        color: 0xff852a,
        transparent: true,
        opacity,
        depthWrite: false,
        blending: T.AdditiveBlending,
      });
    const trace = new T.Line(new T.BufferGeometry().setFromPoints(frames), ink(1));
    const cameras = new T.LineSegments(new T.BufferGeometry().setFromPoints(wires), ink(0.7));
    const ring = new T.LineLoop(
      new T.BufferGeometry().setFromPoints(
        Array.from({ length: 128 }, (_, i) => {
          const a = (i * Math.PI) / 64;
          return new T.Vector3(center.x + radius * Math.cos(a), 0, center.z + radius * Math.sin(a));
        }),
      ),
      ink(0.42),
    );
    // A second additive pass gives dense capture tracks a soft ember core.
    const glow = new T.Points(
      trace.geometry,
      new T.ShaderMaterial({
        transparent: true,
        depthWrite: false,
        blending: T.AdditiveBlending,
        vertexShader: `void main(){
        gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);
        gl_PointSize=12.;
      }`,
        fragmentShader: `void main(){
        float a=1.-smoothstep(0.,.5,length(gl_PointCoord-.5));
        gl_FragColor=vec4(1.,.26,.02,a*.16);
      }`,
      }),
    );
    scene.add(trace, glow, cameras, ring);
    const start = performance.now();
    let last = -Infinity,
      sorted = -1;
    function tick(now: number) {
      if (!still) raf = requestAnimationFrame(tick);
      const w = canvas.clientWidth,
        h = canvas.clientHeight;
      if (!w || !h || (!still && now - last < 30)) return;
      const resize =
        Math.floor(w * renderer.getPixelRatio()) !== canvas.width ||
        Math.floor(h * renderer.getPixelRatio()) !== canvas.height;
      last = now;
      try {
        if (resize) {
          renderer.setSize(w, h, false);
          camera.aspect = w / h;
          camera.updateProjectionMatrix();
        }
        const t = still ? 0 : (now - start) / 1000,
          a = 0.63 + t * 0.105;
        const dir = new T.Vector3(Math.sin(a), 0.53, Math.cos(a)).normalize();
        if (sorted < 0 || t - sorted > 0.6) {
          sort(dir);
          sorted = t;
        }
        camera.position.copy(center).addScaledVector(dir, (radius * 2.95) / Math.min(1, camera.aspect));
        camera.lookAt(center);
        const previous = state.progress;
        const n = Math.floor(previous * frames.length);
        trace.geometry.setDrawRange(0, n);
        cameras.geometry.setDrawRange(0, ends[n - 1] ?? 0);
        uniforms.pixel.value = Math.min(6, Math.min(w, h) * 0.013) * renderer.getPixelRatio();
        uniforms.time.value = t;
        uniforms.settled.value = still ? 1 : Math.min(t * 0.85 - 0.24, 0.15 + 0.85 * previous);
        uniforms.burst.value = state.burst;
        uniforms.scan.value = ring.position.y =
          box.min.y + (box.max.y - box.min.y) * (still ? 0.45 : (t * 0.23 + state.burst * 0.75) % 1);
        ring.material.opacity = 0.42 + state.burst;
        renderer.render(scene, camera);
      } catch {
        fail();
      }
    }
    if (still) {
      state.refresh = () => {
        cancelAnimationFrame(raf);
        raf = requestAnimationFrame(tick);
      };
      observer = new ResizeObserver(state.refresh);
      observer.observe(canvas);
    } else raf = requestAnimationFrame(tick);
    return dispose;
  } catch (error) {
    dispose();
    throw error;
  }
}
