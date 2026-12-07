// node --experimental-strip-types test/browserCheck.test.mts
import assert from 'node:assert/strict';
import { checkSamples, type CheckRequest, type Progress } from '../src/capture/lib/browserCheck/check.ts';
import { extractFeatures, matchFeatures, type GrayImage } from '../src/capture/lib/browserCheck/features.ts';
import { verifyPair } from '../src/capture/lib/browserCheck/geometry.ts';

const width = 480, height = 270;
function noise(w: number, h: number, seed: number): GrayImage {
  let state = seed;
  return { width: w, height: h, data: Uint8Array.from({length: w*h}, () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state >>> 24;
  }) };
}

function bilinear(image: GrayImage, x: number, y: number) {
  const ix = Math.floor(x), iy = Math.floor(y), dx = x-ix, dy = y-iy, i = iy*image.width + ix, d = image.data;
  return (1-dy)*((1-dx)*d[i] + dx*d[i+1]) + dy*((1-dx)*d[i+image.width] + dx*d[i+image.width+1]);
}

// Inverse project a textured plane into each view. Bilinear sampling makes corners move off the pixel grid.
function view(seed: number, pan: number, angle: number, perspective = 0): GrayImage {
  const texture = noise(320, 200, seed), data = new Uint8Array(width*height);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
    const u = x - width/2, v = y - height/2, z = 1 + perspective*u/width;
    const tx = (Math.cos(angle)*u - Math.sin(angle)*v)/z + pan;
    const ty = (Math.sin(angle)*u + Math.cos(angle)*v)/z;
    data[y*width + x] = bilinear(texture, 160 + tx/2.5, 100 + ty/2.5);
  }
  return { width, height, data };
}

const a = view(42, 0, 0), b = view(42, 30.5, .08, .035), c = view(42, -25, -.04);
const noise1 = noise(width, height, 91), noise2 = noise(width, height, 12);
const fa = extractFeatures(a), fb = extractFeatures(b), fn = extractFeatures(noise1);
const overlap = verifyPair(fa, fb), unrelated = verifyPair(fa, fn);
assert.ok(overlap >= 30, `overlap gave ${overlap} inliers`);
assert.ok(unrelated < 12, `unrelated frames gave ${unrelated} inliers`);

// Perfect descriptor matches with scrambled locations should still fail geometry.
const scrambled = { ...fa, points: fa.points.map((_, i) => fa.points[(i+37) % fa.points.length]) };
assert.equal(matchFeatures(fa, scrambled).length, fa.points.length);
assert.ok(verifyPair(fa, scrambled) < 12);
const ambiguous = { ...fb, bits: new Uint32Array(fb.bits.length) };
assert.equal(matchFeatures(ambiguous, ambiguous).length, 0);

// Both source descriptors pass the forward ratio, but only one is the reverse nearest neighbour.
const two = { ...fa, points: fa.points.slice(0, 2), bits: Uint32Array.of(0, 0, 0, 0, 1, 0, 0, 0) };
const far = { ...two, bits: Uint32Array.of(0, 0, 0, 0, 0xffffffff, 0xffffffff, 0xffffffff, 0xffffffff) };
assert.deepEqual(matchFeatures(two, far), [{ a: 0, b: 0 }]);
const collinear = { ...fa, points: fa.points.map((_, i) => ({ x: i, y: 10 })) };
assert.equal(verifyPair(collinear, collinear), 0);

const request: CheckRequest = {
  clips: [{ id: 'walk', duration: 5 }, { id: 'return', duration: 2 }, { id: 'island', duration: 2 }],
  samples: [
    { clipId: 'walk', t: 0, image: a, headingDeg: 350 },
    { clipId: 'return', t: 1, image: b },
    { clipId: 'walk', t: 3, image: noise2 },
    { clipId: 'walk', t: 2, image: noise1 },
    { clipId: 'walk', t: 4, image: c, headingDeg: 35 },
    { clipId: 'island', t: 0, image: view(99, 0, 0) },
    { clipId: 'island', t: 1, image: view(99, 10, .02) },
  ],
};
const progress: Progress[] = [];
const { graph, clips, spans } = checkSamples(request, p => progress.push(p));
assert.deepEqual(graph.frames.map(f => f.component), [0, 0, 2, 3, 0, 5, 5]);
assert.deepEqual(graph.frames.map(f => f.degree), [2, 2, 0, 0, 2, 1, 1]);
assert.deepEqual(spans, [{ clipId: 'walk', from: 1.5, to: 3.5 }]);
assert.deepEqual(clips[0].connectedClips, ['return']);
assert.deepEqual(clips[2].connectedClips, []);
assert.deepEqual(clips[0].directionBins, [1, 1, 0, 0, 0, 0, 0, 0]);
assert.equal(clips[1].directionBins, null);
assert.deepEqual(progress.at(-1), { phase: 'pairs', done: 21, total: 21 });

// Blank frames, a single failed sample and both clip boundaries exercise the replacement policy.
const blank = { width: 40, height: 40, data: new Uint8Array(1600) };
const sample = (t: number) => ({ clipId: 'blank', t, image: blank });
const blankClip = [{ id: 'blank', duration: .8 }];
assert.deepEqual(checkSamples({ clips: blankClip, samples: [sample(.1)] }).spans, []);
assert.deepEqual(checkSamples({ clips: blankClip, samples: [sample(.1), sample(.7)] }).spans, [{ clipId: 'blank', from: 0, to: .8 }]);

// Exclude extraction (once per frame) and warm up before timing the dominant repeated operation.
function medianMs(run: () => unknown) {
  for (let i = 0; i < 3; i++) run();
  const times = Array.from({ length: 15 }, () => { const start = performance.now(); run(); return performance.now() - start; });
  return times.sort((a, b) => a - b)[7].toFixed(2);
}
console.log(`ok browserCheck: ${fa.points.length}/${fb.points.length} features, ${overlap} overlap / ${unrelated} unrelated inliers`);
console.log('ok graph: 4 components, walk 1.5–3.5 s flagged, island disconnected');
console.log(`median (480x270): ${medianMs(() => extractFeatures(a))} ms/frame; match + verify ${medianMs(() => verifyPair(fa, fb))} ms/overlap pair, ${medianMs(() => verifyPair(fa, fn))} ms/unrelated pair`);
