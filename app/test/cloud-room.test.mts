// Copyright (c) 2026 Ricco Marcelino. All rights reserved. Proprietary and confidential — see LICENSE.
/* Run: node --experimental-strip-types test/cloud-room.test.mts */
import { PerspectiveCamera, Vector3 } from 'three';
import { fitFrame, fov, planFloor, roomBounds, roomBuffers, sampleRoom, synthesisePath } from '../src/shared/cloud-room.ts';

let fail = 0;
function check(name: string, ok: boolean) {
  console.log(ok ? 'ok  ' : 'FAIL', name);
  if (!ok) fail++;
}

// An L-shaped room with a column, thick outside padding and an off-centre origin.
const width = 52, height = 34, cell = .2, origin: [number, number] = [-7, 11];
const data = Uint8Array.from({ length: width * height }, (_, k) => {
  const x = k % width, z = Math.floor(k / width);
  return +(x < 3 || z < 2 || x >= 49 || z >= 30 || (x > 30 && z > 12) || (x >= 9 && x < 14 && z >= 10 && z < 14));
});
const grid = { data, meta: { width, height, cell, origin } };
const floor = planFloor(grid, undefined, 2);
const free = (x: number, z: number) =>
  data[Math.floor((z - origin[1]) / cell) * width + Math.floor((x - origin[0]) / cell)] === 0;
const box = roomBounds([floor]);
check('uses the walking surface, excluding the padded border', Math.abs(box.min[0] + 6.4) < 1e-6 && box.max[2] === 17);
check('keeps the interior obstacle lower than the outside walls', floor.walls.some(w => w.top < 3) && floor.walls.some(w => w.top === 3));

const samples = roomBuffers(12000);
let seed = 11;
sampleRoom([floor], samples, 0, 12000, () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32);
let walls = 0, ground = 0, ceiling = 0, valid = true;
for (let i = 0; i < samples.positions.length; i += 3) {
  const [x, y, z] = samples.positions.subarray(i, i + 3);
  const [nx, ny, nz] = samples.normals.subarray(i, i + 3);
  valid &&= y >= 2 && y <= 5 && Math.abs(Math.hypot(nx, ny, nz) - 1) < .00001;
  if (ny) {
    valid &&= free(x, z) && y === (ny > 0 ? 5 : 2);
    if (ny > 0) ceiling++; else ground++;
  } else {
    walls++;
    // Samples on a vertical edge can be on either adjoining cell.
    valid &&= Math.abs((x + 7) / cell - Math.round((x + 7) / cell)) < .00001 ||
      Math.abs((z - 11) / cell - Math.round((z - 11) / cell)) < .00001;
  }
}
check('finite unit normals, free floor and ceiling, walls on the grid', valid);
check('walls denser than the floor, ceiling sparse', walls > ground * 2 && ground > ceiling * 2 && ceiling > 0);

const path = synthesisePath(floor, 3.6);
check('closed, nontrivial eye-level loop', path.length > 20 && path.every(p => p[1] === 3.6) && path[0].every((v, i) => v === path.at(-1)![i]));
check('even between samples the route stays clear of the column and recess', path.slice(1).every(([x, , z], i) =>
  [0, .25, .5, .75, 1].every(t => free(x * t + path[i][0] * (1 - t), z * t + path[i][2] * (1 - t)))));
const empty = planFloor({ ...grid, data: data.slice().fill(1) }, box, 2);
check('no free cell uses the supplied bounds', empty.walls.length === 4 && empty.x0 === box.min[0] && synthesisePath(empty, 3.6).length > 2);

// Verify with Three's actual perspective divide and lens shift across the orbit.
for (const [w, h, fx, fy] of [[1440, 900, .74, .76], [390, 844, .92, .55]]) {
  let fits = true;
  const center = new Vector3(...box.min).lerp(new Vector3(...box.max), .5);
  for (let i = 0; i < 32; i++) {
    const a = i * Math.PI / 16, pitch = .65;
    const { distance, offsetX, offsetY } = fitFrame(box, w / h, a, pitch, fx, fy);
    const cam = new PerspectiveCamera(fov, w / h, .02, 10000);
    cam.position.setFromSphericalCoords(distance, Math.PI / 2 - pitch, a).add(center);
    cam.lookAt(center);
    cam.setViewOffset(w, h, w * offsetX / 2, -h * offsetY / 2, w, h);
    cam.updateMatrixWorld();
    let extent = 0;
    for (const x of [box.min[0], box.max[0]]) for (const y of [box.min[1], box.max[1]]) for (const z of [box.min[2], box.max[2]]) {
      const p = new Vector3(x, y, z).project(cam);
      extent = Math.max(extent, Math.abs(p.x) / fx, Math.abs(p.y) / fy);
    }
    fits &&= extent <= 1.0001 && extent >= .999;
  }
  check(`fits tightly without clipping at ${w} × ${h}`, fits);
}
process.exit(fail ? 1 : 0);
