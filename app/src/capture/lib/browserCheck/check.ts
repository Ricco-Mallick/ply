import { extractFeatures, type GrayImage } from './features.ts';
import { buildGraph, graphLostSpans, summariseClip, type ClipInfo, type SampleTime } from './graph.ts';

export interface CheckRequest {
  clips: ClipInfo[];
  samples: (SampleTime & { image: GrayImage })[];
}
export interface Progress { phase: 'features' | 'pairs'; done: number; total: number }
export type CheckResult = ReturnType<typeof checkSamples>;
export type CheckReply = { type: 'progress'; progress: Progress } | { type: 'result'; result: CheckResult } | { type: 'error'; message: string };

export function checkSamples({ clips, samples }: CheckRequest, progress?: (p: Progress) => void) {
  if (samples.length > 80) throw new Error('Sample at most 80 frames per check');
  const durations = new Map(clips.map(c => [c.id, c.duration]));
  const features = samples.map(({ clipId, t, headingDeg, image }, i) => {
    const duration = durations.get(clipId);
    if (duration === undefined || !Number.isFinite(t) || t < 0 || (duration > 0 && t > duration))
      throw new Error('Sample needs a clip ID and time in seconds within that clip');
    if (Math.max(image.width, image.height) > 480) throw new Error('Resize samples to a maximum long edge of 480 pixels');
    const frame = { clipId, t, headingDeg, features: extractFeatures(image) };
    progress?.({ phase: 'features', done: i + 1, total: samples.length });
    return frame;
  });
  const graph = buildGraph(features, (done, total) => progress?.({ phase: 'pairs', done, total }));
  return { graph, spans: graphLostSpans(graph, clips), clips: clips.map(c => summariseClip(graph, c.id)) };
}
