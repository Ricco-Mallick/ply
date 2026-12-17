// node --experimental-strip-types test/arnav.test.mts
import assert from 'node:assert/strict';
import { arFromTwinMatrix, fitSimilarity, makeFit, resect, wrap, yawTo, type V2 } from '../src/arnav/align.ts';
import { guide, nearestOnRoute } from '../src/arnav/guide.ts';
import { lineUpTargets, planLineUp, roomCorners } from '../src/arnav/targets.ts';

const near = (a: number, b: number, eps: number, msg = '') => assert.ok(Math.abs(a - b) <= eps, `${msg} ${a} vs ${b}`);

// --- similarity fit: recovers a known turn, shift and scale from noisy aimed points
{
  const th = 1.1, s = 1.04, truth = makeFit(Math.cos(th) * s, Math.sin(th) * s, 2.5, -1.2);
  const twin: V2[] = [[-4.8, -3], [4.9, -3.1], [4.7, 3], [-5, 2.9]];
  const ar = twin.map(q => truth.toAr(q));
  const f = fitSimilarity(ar, twin)!;
  near(f.scale, s, 1e-9, 'scale'); near(f.c, truth.c, 1e-9); near(f.n, truth.n, 1e-9); near(f.tx, 2.5, 1e-9); near(f.tz, -1.2, 1e-9); near(f.rms, 0, 1e-9);
  // 5 cm aim noise: still within a few cm, and the residuals show it
  const noisy = ar.map((p, i) => [p[0] + [.05, -.04, .03, -.05][i], p[1] + [-.03, .05, -.05, .04][i]] as V2);
  const g = fitSimilarity(noisy, twin)!; near(g.scale, s, .02); assert.ok(g.rms > .01 && g.rms < .1, `rms ${g.rms}`);
  // a bad aim stands out
  const bad = ar.map((p, i) => i === 2 ? [p[0] + .8, p[1]] as V2 : p);
  const h = fitSimilarity(bad, twin)!; assert.equal(h.residuals.indexOf(Math.max(...h.residuals)), 2);
  // rigid keeps scale 1; two points are enough
  near(fitSimilarity(ar.slice(0, 2), twin.slice(0, 2), true)!.scale, 1, 1e-9);
  assert.equal(fitSimilarity([[0, 0], [0.001, 0]], [[0, 0], [1, 1]]), null);
}

// --- the 4x4 the rehearsal uses to place the twin agrees with toAr
{
  const f = makeFit(Math.cos(.7) * 1.04, Math.sin(.7) * 1.04, 1.7, -2.3), M = arFromTwinMatrix(f, .5, 0);
  const tw = [3, 1.5, -2], x = M[0] * tw[0] + M[4] * tw[1] + M[8] * tw[2] + M[12], y = M[1] * tw[0] + M[5] * tw[1] + M[9] * tw[2] + M[13], z = M[2] * tw[0] + M[6] * tw[1] + M[10] * tw[2] + M[14];
  const a = f.toAr([tw[0], tw[2]]); near(x, a[0], 1e-9); near(z, a[1], 1e-9); near(y, (1.5 - .5) / 1.04, 1e-9, 'height');
  // heading: a twin heading h is the phone heading h + th (nav.ts twinYaw uses atan2(n, c))
  const h = .4, dirTwin = [-Math.sin(h), -Math.cos(h)] as V2, p0 = f.toAr([0, 0]), p1 = f.toAr(dirTwin);
  near(wrap(yawTo(p0, p1) - .7), h, 1e-9, 'yaw');
}

// --- resection: three bearings give the spot and the gyro's offset
{
  const me: V2 = [1.3, -.6], off = 2.2, targets: V2[] = [[-5, 0], [4.8, -3.1], [4.5, 3]];
  const yaws = targets.map(t => wrap(yawTo(me, t) - off));
  const r = resect(yaws, targets, { min: [-6, -4], max: [6, 4] })!;
  near(r.pos[0], me[0], .03, 'x'); near(r.pos[1], me[1], .03, 'z'); near(wrap(r.offset - off), 0, .01, 'off'); assert.ok(r.rms < .5);
  // 2 degrees of aim error moves it by a few tens of cm at most in a classroom
  const r2 = resect(yaws.map((y, i) => y + [2, -2, 1][i] * Math.PI / 180), targets, { min: [-6, -4], max: [6, 4] })!;
  assert.ok(Math.hypot(r2.pos[0] - me[0], r2.pos[1] - me[1]) < .5, 'noisy resection'); assert.equal(resect(yaws.slice(0, 2), targets, { min: [-6, -4], max: [6, 4] }), null);
}

// --- guidance
{
  assert.equal(guide([[0, 0], [0, -.5]], 0, 'Door').arrived, true);
  assert.equal(guide([[0, 0], [0, -5]], 0, 'Door').text, 'Go straight 5.0 m');
  assert.equal(guide([[0, 0], [0, -5]], Math.PI, 'Door').text, 'Turn around');
  assert.equal(guide([[0, 0], [-4, 0]], 0, 'Door').text, 'Turn left');      // the route heads to -x: that is the left when facing -z
  assert.equal(guide([[0, 0], [0, -2], [3, -2]], 0, 'Door').text, 'Turn right in 2.0 m');
  assert.equal(guide(null, 0, 'Door').text, 'No walkable route from here');
  near(nearestOnRoute([1, -1], [[0, 0], [0, -4]]).d, 1, 1e-9);
}

// --- line-up targets from a grid: a 10 x 6 m room turned 20 degrees
{
  const cell = .1, w = 140, h = 140, data = new Uint8Array(w * h).fill(1), a = 20 * Math.PI / 180;
  for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) {
    const x = -7 + (i + .5) * cell, z = -7 + (j + .5) * cell, u = Math.cos(a) * x + Math.sin(a) * z, v = -Math.sin(a) * x + Math.cos(a) * z;
    if (Math.abs(u) < 5 && Math.abs(v) < 3) data[j * w + i] = 0;
  }
  const g = { data, meta: { origin: [-7, -7] as [number, number], cell, width: w, height: h } };
  const cs = roomCorners(g); assert.equal(cs.length, 4);
  const want: V2[] = [[5, 3], [-5, 3], [5, -3], [-5, -3]].map(([u, v]) => [Math.cos(a) * u - Math.sin(a) * v, Math.sin(a) * u + Math.cos(a) * v]);
  for (const wnt of want) assert.ok(cs.some(c => Math.hypot(c[0] - wnt[0], c[1] - wnt[1]) < .2), `corner ${wnt}`);
  const t = lineUpTargets(g, [{ id: 'bb', name: 'Blackboard', p: [-4.9, 1, 0], pinned: true }, { id: 'bb2', name: 'Blackboard 2', p: [-4.9, 1, .4], pinned: true }], true);
  assert.equal(t.filter(x => x.kind === 'corner').length, 4); assert.equal(t.filter(x => x.kind === 'place').length, 1, 'duplicates merged');
  const plan = planLineUp(t, 3); assert.equal(plan.ask.length, 3); assert.equal(plan.ask.length + plan.spare.length, t.length);
}
console.log('arnav: all passed');

// --- several floors (manifest levels): routes over the stairs, heights to draw at, the floor from the phone's height
import { test } from 'node:test';
import { floorFromHeight, pointHeight, routeFloors, routeOnFloor, type NavFloor } from '../src/arnav/floors.ts';

const straight = (a: V2, b: V2): V2[] => [a, [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], b];
const floor2 = (i: number, y: number, plan = true): NavFloor => ({ index: i, name: i ? 'First floor' : 'Ground floor', floorY: y, grid: null, plan: plan ? straight : null, free: null });
const stairs = [{ from: 0, to: 1, path: [[4, 0, 0], [5, 1.5, 0], [6, 3, 0]] as [number, number, number][] }];

test('a route to another floor walks to the stairs, climbs them at their own height and carries on', () => {
  const F = [floor2(0, 0), floor2(1, 3)];
  const r = routeFloors(F, stairs, { level: 0, at: [0, 0] }, { level: 1, at: [10, 0] })!;
  assert.deepEqual(r.map(p => p.level), [0, 0, 0, -1, -1, -1, 1, 1, 1]);
  assert.deepEqual(r.map(p => pointHeight(F, p)), [0, 0, 0, 0, 1.5, 3, 3, 3, 3]);
  const down = routeFloors(F, stairs, { level: 1, at: [10, 0] }, { level: 0, at: [0, 0] })!;
  assert.deepEqual(down.filter(p => p.level < 0).map(p => p.y), [3, 1.5, 0]);  // the same stairs, walked down
  assert.equal(routeFloors(F, [], { level: 0, at: [0, 0] }, { level: 1, at: [10, 0] }), null);  // no stairs: no route
  assert.equal(routeFloors([floor2(0, 0), floor2(1, 3, false)], stairs, { level: 0, at: [0, 0] }, { level: 1, at: [10, 0] }), null);
});

test('each floor\'s map shows its own part of the route and the stairs that touch it', () => {
  const F = [floor2(0, 0), floor2(1, 3)];
  const r = routeFloors(F, stairs, { level: 0, at: [0, 0] }, { level: 1, at: [10, 0] })!;
  assert.deepEqual(routeOnFloor(r, 0), [[[0, 0], [2, 0], [4, 0], [4, 0], [5, 0], [6, 0]]]);
  assert.deepEqual(routeOnFloor(r, 1), [[[4, 0], [5, 0], [6, 0], [6, 0], [8, 0], [10, 0]]]);
});

test('the floor follows the phone up the stairs, and a phone lowered to aim does not drop it a floor', () => {
  const F = [floor2(0, 0), floor2(1, 3)];
  assert.equal(floorFromHeight(F, 0, 1.4, 1.4, 0), 0);
  assert.equal(floorFromHeight(F, 0, 1.4, 2.9, 0), 0);   // half way up the stairs
  assert.equal(floorFromHeight(F, 0, 1.4, 4.3, 0), 1);   // up there
  assert.equal(floorFromHeight(F, 0, 1.4, 3.8, 1), 1);   // on the first floor, phone lowered 0.6 m to aim at the floor
  assert.equal(floorFromHeight(F, 0, 1.4, 1.5, 1), 0);   // back down
  assert.equal(floorFromHeight([floor2(0, 0)], 0, 1.4, 9, 0), 0);  // one floor: nothing to follow
});

// --- line up with a photo: one match fixes turn and shift; two average; disagreement shows
{
  const { fitFromPoses } = await import('../src/arnav/align.ts');
  const th = 2.2, truth = makeFit(Math.cos(th), Math.sin(th), -3.1, 4.4);   // rigid: the phone tracks in metres
  const twinYawOf = (arYaw: number) => wrap(arYaw - th);
  const shot = (q: V2, twinYaw: number) => ({ ar: truth.toAr(q), arYaw: wrap(twinYaw + th), twin: q, twinYaw });
  const one = fitFromPoses([shot([1.7, -4], .4)])!;
  near(one.c, truth.c, 1e-9); near(one.n, truth.n, 1e-9); near(one.tx, -3.1, 1e-9); near(one.tz, 4.4, 1e-9);
  const p = one.toTwin(truth.toAr([-2, 3])); near(p[0], -2, 1e-9); near(p[1], 3, 1e-9);
  near(wrap(1 - Math.atan2(one.n, one.c)), twinYawOf(1), 1e-9, 'twin heading');
  // two matches, each 2 degrees and 10 cm off in opposite ways: the average lands close, and says how far they disagree
  const a = shot([1.7, -4], .4), b = shot([-2.6, -3.9], 2.9);
  a.arYaw += .035; b.arYaw -= .035; a.ar = [a.ar[0] + .1, a.ar[1]]; b.ar = [b.ar[0] - .1, b.ar[1]];
  const two = fitFromPoses([a, b])!;
  near(Math.atan2(two.n, two.c), th, .002, 'turn'); assert.ok(two.turnDeg > 1.5 && two.turnDeg < 2.5, `turnDeg ${two.turnDeg}`);
  assert.ok(Math.max(...two.residuals) < .3, `residuals ${two.residuals}`);
  assert.equal(fitFromPoses([]), null);
}

// --- which photos to line up with: a view across the room beats a close-up of a wall, and a photo from outside the room comes last
{
  const { forwardOf, rankViews, photoOnScreen } = await import('../src/arnav/views.ts');
  const yawQ = (yaw: number, pitch = 0): [number, number, number, number] => {  // three.js YXZ euler (pitch, yaw, 0) as a quaternion
    const cy = Math.cos(yaw / 2), sy = Math.sin(yaw / 2), cp = Math.cos(pitch / 2), sp = Math.sin(pitch / 2);
    return [sp * cy, cp * sy, -sp * sy, cp * cy];
  };
  const f = forwardOf(yawQ(0)); near(f[0], 0, 1e-12); near(f[2], -1, 1e-12);
  const g = forwardOf(yawQ(Math.PI / 2)); near(g[0], -1, 1e-12, 'yaw 90 looks down -x');
  near(forwardOf(yawQ(0, .3))[1], Math.sin(.3), 1e-12, 'pitch up');
  const box = { min: [-5, -5] as V2, max: [5, 5] as V2 };
  const P = (name: string, x: number, z: number, q: [number, number, number, number]) => ({ name, image: name, width: 1280, height: 720, fy: 540, position: [x, 1.5, z] as [number, number, number], quaternion: q });
  const r = rankViews([P('wall', 0, -4.5, yawQ(0)), P('across', 0, 4.5, yawQ(0)), P('floor', 0, 4.5, yawQ(0, -1.2)), P('outside', 9, 0, yawQ(0))], box);
  assert.deepEqual(r.map(v => v.name), ['across', 'wall', 'floor', 'outside']);
  near(r[0].reach, 9.4, .11, 'reach'); near(r[0].yaw, 0, 1e-9); near(r[0].x, 0, 1e-9); near(r[0].z, 4.5, 1e-9);
  // the photo is drawn at the camera's own focal length, centred
  const L = photoOnScreen({ width: 1280, height: 720, fy: 540 }, 400, 800, 2 * Math.atan(400 / 600));
  near(L.width, 1280 * 600 / 540, 1e-9); near(L.left + L.width / 2, 200, 1e-9); near(L.top + L.height / 2, 400, 1e-9);
}
console.log('photo line-up ok');

// --- landmarks: a stage from the podium, exits by side, the rows, and no "front row" up on the stage
{
  const { landmarks } = await import('../src/arnav/landmarks.ts');
  const pl = (id: string, cls: string, x: number, z: number) => ({ id, name: id, p: [x, 0, z] as [number, number, number], ai: { cls, conf: .9 } });
  const P = [pl('podium', 'podium', -8, 0), pl('desk', 'desk', -9, 1), pl('panel chair', 'chair', -9, -1),
    pl('d1', 'door', 8, 4.5), pl('d2', 'door', 8.5, 4.5), pl('d3', 'door', 8, -4.5)];
  for (let x = -4; x <= 6; x += 2) for (let z = -3; z <= 3; z += 1) P.push(pl(`c${x},${z}`, 'chair', x, z));
  const L = landmarks(P, { min: [-10, -5], max: [10, 5] }), by = (n: string) => L.find(l => l.name === n);
  assert.ok(by('Stage'), 'stage'); near(by('Stage')!.p[0], -8, 1e-9);
  // facing the stage (-x), +z is on the left: the two doors at z 4.5 are one exit, at the back left
  assert.ok(by('Doors, back left') && by('Doors, back right'), L.map(l => l.name).join(' | '));
  assert.equal(L.filter(l => l.cat === 'Exits').length, 2);
  near(by('Front row seats')!.p[0], -4, 1e-9, 'front row is the audience, not the panel chair on stage'); near(by('Front row seats')!.p[2], 0, 1e-9);
  near(by('Back row seats')!.p[0], 6, 1e-9);
  assert.ok(L.every(l => l.id.startsWith('lm-')));
}
console.log('landmarks ok');
