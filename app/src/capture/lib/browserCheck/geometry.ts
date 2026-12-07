import { fitHomography, type Px } from '../../../shared/markerPose.ts';
import { matchFeatures, type Features } from './features.ts';
import { random } from './random.ts';

function normalise(f: Features, index: number): Px {
  const { x, y } = f.points[index], scale = Math.max(f.width, f.height);
  return { x: (x - f.width/2) / scale, y: (y - f.height/2) / scale };
}

// Four collinear or nearly coincident features can fit a numerically meaningless warp.
function wellSpread(points: Px[]) {
  for (let i = 0; i < 4; i++) {
    const a = points[i], b = points[(i+1)%4], c = points[(i+2)%4];
    if (Math.abs((b.x-a.x)*(c.y-a.y) - (b.y-a.y)*(c.x-a.x)) < 0.0005) return false;
  }
  return true;
}

export function verifyPair(a: Features, b: Features): number {
  const matches = matchFeatures(a, b), n = matches.length;
  if (n < 4) return 0;
  const src = matches.map(m => normalise(a, m.a)), dst = matches.map(m => normalise(b, m.b));
  const tol = 3 / Math.max(b.width, b.height), next = random(701);
  let best = 0, trials = 96;
  for (let t = 0; t < trials; t++) {
    const ids: number[] = [];
    while (ids.length < 4) {
      const id = Math.floor(next() * n);
      if (!ids.includes(id)) ids.push(id);
    }
    const p = ids.map(i => src[i]), q = ids.map(i => dst[i]);
    if (!wellSpread(p) || !wellSpread(q)) continue;
    const H = fitHomography(p, q);
    if (!H) continue;
    const [u, v, w] = H;
    let count = 0;
    for (let i = 0; i < n; i++) {
      const { x, y } = src[i], z = w[0]*x + w[1]*y + 1;
      const dx = (u[0]*x + u[1]*y + u[2])/z - dst[i].x, dy = (v[0]*x + v[1]*y + v[2])/z - dst[i].y;
      if (dx*dx + dy*dy <= tol*tol) count++;
    }
    if (count > best) {
      best = count;
      // For a mostly clean pair, stop once the estimated chance of missing a clean sample is under 1%.
      trials = Math.min(trials, Math.ceil(Math.log(0.01) / Math.log1p(-((best/n) ** 4))));
    }
  }
  return best;
}
