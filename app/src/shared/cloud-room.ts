// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
import type { Grid } from '../walk/collider';
import type { SceneManifest } from '../walk/scene';

type Bounds = NonNullable<SceneManifest['bounds']>;
type Point = [number, number, number];
type Corner = [number, number];
type Loop = { corners: Corner[]; cells: number[]; area: number };
export const wallHeight = 3; // illustrative wall height in metres, not a measurement

// Walk the exposed grid edges with free space on the right. Winding distinguishes
// the outside walls from islands of blocked cells (e.g. the chapel pews).
function contours(grid: Grid, free: number[]) {
  const { data, meta: { width: w, height: h, cell, origin } } = grid;
  const stride = w + 1;
  const edges = new Map<number, number>();
  for (let k = 0; k < data.length; k++) {
    if (data[k]) continue;
    free.push(k);
    const x = k % w, v = k + Math.floor(k / w);
    if (k < w || data[k - w]) edges.set(v * 4, k);
    if (x === w - 1 || data[k + 1]) edges.set((v + 1) * 4 + 1, k);
    if (k >= w * (h - 1) || data[k + w]) edges.set((v + stride + 1) * 4 + 2, k);
    if (!x || data[k - 1]) edges.set((v + stride) * 4 + 3, k);
  }
  const loops: Loop[] = [], step = [1, stride, -1, -stride];
  for (let edge of edges.keys()) {
    const corners: Corner[] = [], cells: number[] = [];
    let area = 0;
    while (edges.has(edge)) {
      const dir = edge % 4, v = Math.floor(edge / 4), next = v + step[dir];
      const x = v % stride, z = Math.floor(v / stride);
      corners.push([origin[0] + x * cell, origin[1] + z * cell]);
      cells.push(edges.get(edge)!);
      edges.delete(edge);
      if (dir === 1) area += x;
      if (dir === 3) area -= x;
      edge = next * 4 + ((dir + 1) % 4);
      if (!edges.has(edge)) edge = next * 4 + dir;
      if (!edges.has(edge)) edge = next * 4 + ((dir + 3) % 4);
    }
    loops.push({ corners, cells, area: area * cell * cell });
  }
  return loops.sort((a, b) => b.area - a.area);
}

// Simplify the noisy depth boundary before extruding it into walls.
function simplify(points: Corner[], tolerance: number) {
  const result: Corner[] = [];
  function segment(first: number, last: number) {
    const [x, z] = points[first], [u, v] = points[last % points.length];
    const dx = u - x, dz = v - z, length2 = dx * dx + dz * dz;
    let split = -1, max = tolerance ** 2;
    for (let i = first + 1; i < last; i++) {
      const a = points[i][0] - x, b = points[i][1] - z;
      const t = length2 ? Math.max(0, Math.min(1, (a * dx + b * dz) / length2)) : 0;
      const d = (a - t * dx) ** 2 + (b - t * dz) ** 2;
      if (d > max) { max = d; split = i; }
    }
    if (split < 0) result.push(points[first]);
    else { segment(first, split); segment(split, last); }
  }
  segment(0, points.length);
  return result.length >= 3 ? result : points;
}

export function planFloor(grid: Grid | null, bounds?: Bounds, floorY = 0) {
  const free: number[] = [];
  const loops = grid ? contours(grid, free) : [];
  if (!loops.length) {
    const [x, , z] = bounds?.min ?? [-4, 0, -3], [u, , v] = bounds?.max ?? [4, 3, 3];
    grid = null;
    loops.push({ corners: [[x, z], [u, z], [u, v], [x, v]], area: (u - x) * (v - z), cells: [] });
  }
  const walls = [];
  let wallArea = 0, x0 = Infinity, z0 = Infinity, x1 = -Infinity, z1 = -Infinity;
  for (const loop of loops) {
    if (loop !== loops[0] && Math.abs(loop.area) < 0.12) continue; // isolated depth specks
    const corners = simplify(loop.corners, .18);
    const top = loop.area > 0 ? wallHeight : 1.05;
    for (let j = 0; j < corners.length; j++) {
      const [x, z] = corners[j], [u, v] = corners[(j + 1) % corners.length];
      x0 = Math.min(x0, x); x1 = Math.max(x1, x); z0 = Math.min(z0, z); z1 = Math.max(z1, z);
      const dx = u - x, dz = v - z, size = Math.hypot(dx, dz);
      if (!size) continue;
      wallArea += size * top;
      walls.push({ x, z, dx, dz, top, divisions: Math.max(1, Math.round(size / .65)), nx: dz / size, nz: -dx / size, end: wallArea });
    }
  }
  return { grid, free, walls, wallArea, floorY, x0, x1, z0, z1, perimeter: loops[0].cells, area: loops[0].area };
}

type Floor = ReturnType<typeof planFloor>;

export function synthesisePath(floor: Floor, eye: number): Point[] {
  const { grid, perimeter, x0, z0, x1, z1 } = floor;
  if (!grid || perimeter.every(k => k === perimeter[0])) {
    // A bounds-only scene, or a single isolated free cell.
    const { cell = 0, origin = [0, 0], width = 1 } = grid?.meta ?? {};
    const cx = grid ? origin[0] + (perimeter[0] % width + .5) * cell : (x0 + x1) / 2;
    const cz = grid ? origin[1] + (Math.floor(perimeter[0] / width) + .5) * cell : (z0 + z1) / 2;
    const path: Point[] = [];
    for (let i = 0; i < 96; i++) {
      const a = i * Math.PI / 48;
      const x = .33 * Math.cos(a) - .035 * Math.cos(3 * a);
      const z = .30 * Math.sin(a) + .06 * Math.sin(2 * a) + .04 * Math.sin(3 * a);
      path.push([cx + (cell || x1 - x0) * x, eye, cz + (cell || z1 - z0) * z]);
    }
    return [...path, path[0]];
  }

  // Inset the walk by up to 30 cm. Stop before a narrow aisle disconnects
  // the route. Smooth only within the clearance we just established.
  const { origin, width, height, cell } = grid.meta;
  let data = grid.data, cells = perimeter, inset = 0;
  for (let i = 1; i <= Math.min(6, Math.round(.30 / cell)); i++) {
    const next = new Uint8Array(data.length).fill(1);
    for (const k of floor.free) {
      if (k < width || k >= width * (height - 1) || k % width === 0 || k % width === width - 1) continue;
      if (!(data[k] || data[k - 1] || data[k + 1] || data[k - width] || data[k + width])) next[k] = 0;
    }
    const loop = contours({ data: next, meta: grid.meta }, [])[0];
    if (!loop || loop.cells.length < 8 || loop.area < floor.area * .56) break;
    cells = loop.cells;
    data = next;
    inset = i;
  }
  // At a concave turn include the shared neighbour, avoiding a diagonal
  // shortcut through the obstacle.
  const path: Point[] = [];
  const add = (k: number) => path.push([origin[0] + (k % width + .5) * cell, eye, origin[1] + (Math.floor(k / width) + .5) * cell]);
  let last = cells.at(-1)!;
  for (const k of cells) {
    if (k === last) continue;
    if (k % width !== last % width && Math.floor(k / width) !== Math.floor(last / width)) {
      const side = last - last % width + k % width;
      add(data[side] ? k + last - side : side);
    }
    add(k);
    last = k;
  }
  const smooth = path.map((p, i): Point => {
    let x = p[0], z = p[2];
    for (let j = 1; j <= inset; j++) {
      const a = path[(i + j) % path.length], b = path[(i - j + path.length) % path.length];
      x += a[0] + b[0];
      z += a[2] + b[2];
    }
    return [x / (2 * inset + 1), eye, z / (2 * inset + 1)];
  });
  return [...smooth, smooth[0]];
}

export function roomBounds(floors: Floor[]): Bounds {
  return {
    min: [Math.min(...floors.map(f => f.x0)), Math.min(...floors.map(f => f.floorY)), Math.min(...floors.map(f => f.z0))],
    max: [Math.max(...floors.map(f => f.x1)), Math.max(...floors.map(f => f.floorY)) + wallHeight, Math.max(...floors.map(f => f.z1))],
  };
}

export function roomBuffers(count: number) {
  const positions = new Float32Array(count * 3), normals = new Float32Array(count * 3), seeds = new Float32Array(count * 3);
  return { positions, normals, seeds };
}

// Fill in slices so a large room doesn't block Spark's progress events. Index
// order is also arrival order, allowing one increasing draw range on the GPU.
export function sampleRoom(
  floors: Floor[], buffers: ReturnType<typeof roomBuffers>,
  first = 0, end = buffers.positions.length / 3, rand = Math.random,
) {
  const { positions, normals, seeds } = buffers;
  for (let i = first; i < end; i++) {
    const { grid, free, walls, wallArea, x0, x1, z0, z1, floorY } = floors[i % floors.length];
    const j = 3 * i, kind = rand();
    let x, y, z, brightness;
    if (kind < .74) {
      const pick = rand() * wallArea;
      let lo = 0, hi = walls.length - 1;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (pick < walls[mid].end) hi = mid;
        else lo = mid + 1;
      }
      const wall = walls[lo];
      const edge = rand();
      // A few vertical runs keep the direction of the walls legible at a distance.
      const t = edge < .10 ? Math.floor(rand() * wall.divisions) / wall.divisions : rand();
      x = wall.x + t * wall.dx;
      z = wall.z + t * wall.dz;
      y = wall.top * (edge > .94 ? 1 : edge > .89 ? 0 : rand());
      normals[j] = wall.nx;
      normals[j + 2] = wall.nz;
      brightness = edge < .10 || edge > .89 ? .91 : .76;
    } else {
      if (grid) {
        const { origin, cell, width } = grid.meta, k = free[Math.floor(rand() * free.length)];
        x = origin[0] + (k % width + rand()) * cell;
        z = origin[1] + (Math.floor(k / width) + rand()) * cell;
      } else {
        x = x0 + (x1 - x0) * rand();
        z = z0 + (z1 - z0) * rand();
      }
      y = kind > .955 ? wallHeight : 0;
      normals[j + 1] = y ? 1 : -1;
      brightness = y ? .14 : .59;
    }
    positions[j] = x;
    positions[j + 1] = floorY + y;
    positions[j + 2] = z;
    seeds[j] = rand();
    seeds[j + 1] = y / wallHeight;
    seeds[j + 2] = brightness;
  }
}

export const fov = 36;

// Project all eight corners. Solve for the nearest distance that fits both
// dimensions, then offset the lens to centre the asymmetric perspective view.
export function fitFrame(bounds: Bounds, aspect: number, yaw: number, pitch: number, width: number, height: number) {
  const { min, max } = bounds, tan = Math.tan(fov * Math.PI / 360);
  const c = Math.cos(yaw), s = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  const corners = [];
  let near = 0;
  for (let i = 0; i < 8; i++) {
    const x = (max[0] - min[0]) * (i & 1 ? .5 : -.5);
    const y = (max[1] - min[1]) * (i & 2 ? .5 : -.5);
    const z = (max[2] - min[2]) * (i & 4 ? .5 : -.5);
    const depth = (x * s + z * c) * cp + y * sp;
    near = Math.max(near, depth);
    corners.push({ x: (x * c - z * s) / (tan * aspect), y: (y * cp - (x * s + z * c) * sp) / tan, depth });
  }
  let far = near + Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]) / (tan * Math.min(width * aspect, height));
  let offsetX = 0, offsetY = 0;
  for (let i = 0; i < 16; i++) {
    const d = (near + far) / 2;
    let left = Infinity, right = -Infinity, bottom = Infinity, top = -Infinity;
    for (const p of corners) {
      const x = p.x / (d - p.depth), y = p.y / (d - p.depth);
      left = Math.min(left, x); right = Math.max(right, x);
      bottom = Math.min(bottom, y); top = Math.max(top, y);
    }
    if (right - left > width * 2 || top - bottom > height * 2) near = d;
    else { far = d; offsetX = (left + right) / 2; offsetY = (top + bottom) / 2; }
  }
  return { distance: far, offsetX, offsetY };
}
