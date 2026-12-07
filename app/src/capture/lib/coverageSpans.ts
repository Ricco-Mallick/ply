export interface Span { clipId: string; from: number; to: number }

/** Two consecutive failed samples merit a replacement. Keep half a second of context within the clip. */
export function clipLostSpans(clipId: string, duration: number, samples: { t: number; lost: boolean }[]): Span[] {
  const sorted = [...samples].sort((a, b) => a.t - b.t), out: Span[] = [];
  for (let i = 0; i < sorted.length;) {
    if (!sorted[i].lost) { i++; continue; }
    const start = i;
    while (i < sorted.length && sorted[i].lost) i++;
    if (i - start >= 2) out.push({ clipId, from: Math.max(0, sorted[start].t - .5), to: Math.min(duration || 1e9, sorted[i - 1].t + .5) });
  }
  return out;
}
