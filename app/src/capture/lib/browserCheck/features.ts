import { random } from './random.ts';
import type { Px } from '../../../shared/markerPose.ts';

export interface GrayImage { width: number; height: number; data: Uint8Array | Uint8ClampedArray }
export interface Features { width: number; height: number; points: Px[]; bits: Uint32Array }
const LIMIT = 192, WORDS = 4, BORDER = 12;
const circle = [[0,-3],[1,-3],[2,-2],[3,-1],[3,0],[3,1],[2,2],[1,3],
                [0,3],[-1,3],[-2,2],[-3,1],[-3,0],[-3,-1],[-2,-2],[-1,-3]];

// FAST-9: any nine consecutive samples on the ring must be brighter or darker than the centre.
function fast(data: GrayImage['data'], i: number, ring: number[]) {
  const centre = data[i], lo = centre - 18, hi = centre + 18;
  // Every arc of nine touches at least one pixel of each opposite pair.
  for (const k of [0, 4]) {
    const a = data[i + ring[k]], b = data[i + ring[k + 8]];
    if (a >= lo && a <= hi && b >= lo && b <= hi) return 0;
  }
  let bright = 0, dark = 0, longest = 0, contrast = 0;
  for (let k = 0; k < 24; k++) {
    const v = data[i + ring[k & 15]];
    bright = v > hi ? bright + 1 : 0;
    dark = v < lo ? dark + 1 : 0;
    longest = Math.max(longest, bright, dark);
    if (k < 16) contrast += Math.abs(v - centre);
  }
  return longest >= 9 ? contrast : 0;
}

// A fixed, original pattern in a disc. Pre-rotate it so descriptor bits only need pixel comparisons.
function makePatterns() {
  const next = random(1979), samples: Px[] = [];
  while (samples.length < 2 * 32 * WORDS) {
    const x = Math.round(next() * 20 - 10), y = Math.round(next() * 20 - 10);
    if (x*x + y*y <= 100) samples.push({ x, y });
  }
  return Array.from({ length: 32 }, (_, i) => {
    const a = 2 * Math.PI * i / 32, c = Math.cos(a), s = Math.sin(a);
    return samples.map(({ x, y }) => ({ x: Math.round(c*x - s*y), y: Math.round(s*x + c*y) }));
  });
}
const patterns = makePatterns();

function orientation(image: GrayImage, i: number) {
  let mx = 0, my = 0;
  for (let y = -8; y <= 8; y++) {
    const half = Math.floor(Math.sqrt(64 - y*y));
    for (let x = -half; x <= half; x++) {
      const value = image.data[i + y * image.width + x];
      mx += x * value; my += y * value;
    }
  }
  return Math.round(Math.atan2(my, mx) * 32 / (2 * Math.PI)) & 31;
}

export function extractFeatures(image: GrayImage): Features {
  const { width, height, data } = image;
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0 || data.length !== width * height)
    throw new Error('Expected one grayscale byte per pixel');
  const ring = circle.map(([x, y]) => x + y * width);
  // Keep the strongest corner in each small cell before ranking. A textured poster should not take every slot.
  const cell = Math.max(8, Math.floor(Math.sqrt(width * height / (3 * LIMIT)))), cols = Math.ceil(width / cell);
  const best = new Int32Array(cols * Math.ceil(height / cell)), scores = new Uint16Array(best.length);
  for (let y = BORDER; y < height - BORDER; y++) for (let x = BORDER; x < width - BORDER; x++) {
    const i = y * width + x, score = fast(data, i, ring), bin = Math.floor(y / cell) * cols + Math.floor(x / cell);
    if (score > scores[bin]) { scores[bin] = score; best[bin] = i; }
  }
  const ranked = Array.from(best.keys()).filter(k => scores[k]).sort((a, b) => scores[b] - scores[a]);
  const points: Px[] = [], occupied = new Uint8Array(data.length);
  for (const bin of ranked) {
    const i = best[bin], x = i % width, y = Math.floor(i / width);
    if (occupied[i]) continue;
    points.push({ x, y });
    for (let dy = -4; dy <= 4; dy++) occupied.fill(1, i + dy * width - 4, i + dy * width + 5);
    if (points.length === LIMIT) break;
  }

  // Compare 3x3 patch sums to tolerate resampling and sensor noise. Division by nine cancels.
  const smooth = new Uint16Array(data.length);
  for (let y = 1; y < height - 1; y++) {
    let left = 0, middle = data[y*width] + data[(y-1)*width] + data[(y+1)*width];
    for (let x = 1; x < width; x++) {
      const i = y * width + x, right = data[i - width] + data[i] + data[i + width];
      smooth[i - 1] = left + middle + right;
      left = middle; middle = right;
    }
  }
  const bits = new Uint32Array(points.length * WORDS);
  points.forEach(({ x, y }, k) => {
    const i = y * width + x, pattern = patterns[orientation(image, i)];
    for (let j = 0; j < WORDS * 32; j++) {
      const a = pattern[2*j], b = pattern[2*j + 1];
      if (smooth[i + a.y*width + a.x] < smooth[i + b.y*width + b.x]) bits[k*WORDS + (j >>> 5)] |= 1 << (j & 31);
    }
  });
  return { width, height, points, bits };
}

function popcount(x: number) {
  x -= (x >>> 1) & 0x55555555;
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  return Math.imul((x + (x >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24;
}

export interface Match { a: number; b: number }
export function matchFeatures(a: Features, b: Features): Match[] {
  const reverse = new Int32Array(b.points.length).fill(-1), distances = new Uint8Array(b.points.length).fill(255);
  const candidates: Match[] = [];
  if (b.points.length < 2) return candidates;
  for (let i = 0; i < a.points.length; i++) {
    let nearest = -1, first = 255, second = 255;
    for (let j = 0; j < b.points.length; j++) {
      let d = 0;
      for (let w = 0; w < WORDS; w++) d += popcount(a.bits[i*WORDS + w] ^ b.bits[j*WORDS + w]);
      if (d < distances[j]) { distances[j] = d; reverse[j] = i; }
      else if (d === distances[j]) reverse[j] = -1;
      if (d < first) { second = first; first = d; nearest = j; }
      else if (d < second) second = d;
    }
    if (first <= 38 && first < 0.8 * second) candidates.push({ a: i, b: nearest });
  }
  return candidates.filter(m => reverse[m.b] === m.a);
}
