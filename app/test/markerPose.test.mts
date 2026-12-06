// node --experimental-strip-types test/markerPose.test.mts
import assert from 'node:assert/strict';
import { apply, combine, fitFromMatrix, fromPoseQ, fromRT, invRigid, markerInCamera, mul, sighting, yawMatrix, type K, type M4 } from '../src/shared/markerPose.ts';

const k: K = { fx: 900, fy: 900, cx: 640, cy: 360 };
const size = 0.18;
// the marker on a wall in the twin: centre (2, 1.4, -3), facing +z (x along +x, y up, out of the face +z)
const twinM = fromPoseQ([2, 1.4, -3], [1, 0, 0, 0]);
// the room's XR frame: the twin turned 40 deg about +y and moved
const truth = [40 * Math.PI / 180, 0.7, 0.02, -1.1];
const xrT = yawMatrix(truth);
const xrM = mul(xrT, twinM);

function lookAt(eye: number[], target: number[]): M4 {  // xr_from_camera, OpenGL camera looking down -z
  const f = target.map((v, i) => v - eye[i]), n = Math.hypot(...f), z = f.map(v => -v / n);
  const up = [0, 1, 0], x0 = [up[1] * z[2] - up[2] * z[1], up[2] * z[0] - up[0] * z[2], up[0] * z[1] - up[1] * z[0]], xn = Math.hypot(...x0), x = x0.map(v => v / xn);
  const y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
  return fromRT([[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]], eye);
}
function project(xrCam: M4, pW: number[]) {  // pixel (y down) of a world point
  const c = apply(invRigid(xrCam), pW);  // OpenGL camera: looking -z
  return { x: k.fx * c[0] / -c[2] + k.cx, y: -k.fy * c[1] / -c[2] + k.cy };
}
const h = size / 2, cornersMarker = [[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]];
const centreXr = apply(xrM, [0, 0, 0]), normalXr = apply(xrM, [0, 0, 1]).map((v, i) => v - centreXr[i]);

const ss: number[][] = [];
let seed = 7; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - .5);
for (let i = 0; i < 12; i++) {
  const a = (-30 + 60 * i / 11) * Math.PI / 180, d = 1.2 + (i % 3) * .5;
  // stand in front of the face, at eye height, looking at the marker
  const side = [normalXr[2], 0, -normalXr[0]];
  const eye = [0, 1, 2].map(j => centreXr[j] + d * (Math.cos(a) * normalXr[j] + Math.sin(a) * side[j]) + (j === 1 ? .1 : 0));
  const cam = lookAt(eye, centreXr.map((v, j) => v + .03 * rnd() * (j !== 1 ? 1 : 0)));
  const px = cornersMarker.map(p => project(cam, apply(xrM, p))).map(p => ({ x: p.x + rnd() * 0.8, y: p.y + rnd() * 0.8 }));  // sub-pixel noise
  const cm = markerInCamera(px, k, size); assert.ok(cm, 'pose from corners');
  // without noise the camera-frame marker pose must match exactly
  if (i === 0) {
    const exact = markerInCamera(cornersMarker.map(p => project(cam, apply(xrM, p))), k, size)!;
    const want = mul(invRigid(cam), xrM);
    for (let j = 0; j < 16; j++) assert.ok(Math.abs(exact[j] - want[j]) < 1e-6, `camera_from_marker[${j}] ${exact[j]} vs ${want[j]}`);
  }
  ss.push(sighting(cam, cm!, twinM));
}
const got = combine(ss)!;
const yawErr = Math.abs(got.s[0] - truth[0]) * 180 / Math.PI, posErr = Math.hypot(got.s[1] - truth[1], got.s[2] - truth[2], got.s[3] - truth[3]);
assert.ok(yawErr < 0.6, `yaw off by ${yawErr.toFixed(2)} deg`);
assert.ok(posErr < 0.04, `offset off by ${(posErr * 100).toFixed(1)} cm`);
// a point 4 m from the marker lands where it should (what the user sees: a red wall far from the sheet)
const far = [6, 1.2, -1], err = Math.hypot(...apply(yawMatrix(got.s), far).map((v, i) => v - apply(xrT, far)[i]));
assert.ok(err < 0.10, `a point 4 m away is off by ${(err * 100).toFixed(1)} cm`);
console.log(`ok markerPose: yaw ${yawErr.toFixed(2)} deg, offset ${(posErr * 100).toFixed(1)} cm, 4 m away ${(err * 100).toFixed(1)} cm, spread ${(got.spreadM * 100).toFixed(1)} cm`);

// AR navigation's floor fit agrees with the full transform, both ways
const fit = fitFromMatrix(xrT);
for (const q of [[0, 0], [3, -2], [-4.5, 7]] as [number, number][]) {
  const a = fit.toAr(q), b = apply(xrT, [q[0], 0, q[1]]);
  assert.ok(Math.hypot(a[0] - b[0], a[1] - b[2]) < 1e-9, 'toAr matches');
  const back = fit.toTwin(a); assert.ok(Math.hypot(back[0] - q[0], back[1] - q[1]) < 1e-9, 'toTwin inverts toAr');
}
console.log('ok fitFromMatrix');
