import { clipLostSpans } from '../coverageSpans.ts';
import { verifyPair } from './geometry.ts';
import type { Features } from './features.ts';

export interface ClipInfo { id: string; duration: number }
export interface SampleTime { clipId: string; t: number; headingDeg?: number | null }
export interface FeaturedSample extends SampleTime { features: Features }
export interface Edge { a: number; b: number; inliers: number }
export interface FrameNode extends SampleTime { component: number; degree: number }
export interface MatchGraph { frames: FrameNode[]; edges: Edge[] }
const MIN_INLIERS = 12;

export function buildGraph(samples: FeaturedSample[], progress?: (done: number, total: number) => void): MatchGraph {
  const edges: Edge[] = [], neighbours = samples.map((): number[] => []);
  const total = samples.length * (samples.length - 1) / 2;
  let done = 0;
  for (let a = 0; a + 1 < samples.length; a++) {
    for (let b = a + 1; b < samples.length; b++) {
      const inliers = verifyPair(samples[a].features, samples[b].features);
      if (inliers >= MIN_INLIERS) {
        edges.push({ a, b, inliers }); neighbours[a].push(b); neighbours[b].push(a);
      }
      done++;
    }
    progress?.(done, total);
  }

  // A bridge in a distant clip can join two runs that never overlap directly.
  const frames = samples.map(({ clipId, t, headingDeg }) => ({ clipId, t, headingDeg, degree: 0, component: -1 }));
  for (let i = 0; i < frames.length; i++) {
    if (frames[i].component !== -1) continue;
    frames[i].component = i;
    const stack = [i];
    while (stack.length) {
      const f = stack.pop()!;
      frames[f].degree = neighbours[f].length;
      for (const j of neighbours[f]) if (frames[j].component === -1) {
        frames[j].component = i; stack.push(j);
      }
    }
  }
  return { frames, edges };
}

export function graphLostSpans(graph: MatchGraph, clips: ClipInfo[]) {
  return clips.flatMap(c => clipLostSpans(c.id, c.duration, graph.frames
    .filter(f => f.clipId === c.id).map(f => ({ t: f.t, lost: f.degree === 0 }))));
}

export function summariseClip(graph: MatchGraph, clipId: string) {
  const frames = graph.frames.filter(f => f.clipId === clipId).sort((a, b) => a.t - b.t);
  const components = [...new Set(frames.map(f => f.component))];
  const connectedClips = [...new Set(graph.frames.filter(f => f.clipId !== clipId && components.includes(f.component)).map(f => f.clipId))];

  // Headings may be relative to the device session. Bin turns from the clip's first valid heading.
  const bins = Array<number>(8).fill(0);
  let first: number | undefined;
  for (const { headingDeg } of frames) {
    if (headingDeg == null || !Number.isFinite(headingDeg)) continue;
    first ??= headingDeg;
    const sector = Math.round((headingDeg - first) / 45);
    bins[((sector % 8) + 8) % 8]++;
  }
  return { clipId, components, connectedClips, directionBins: first === undefined ? null : bins };
}
