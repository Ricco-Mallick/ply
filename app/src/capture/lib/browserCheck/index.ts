import type { CheckReply, CheckRequest, CheckResult, Progress } from './check.ts';
export type { CheckRequest, CheckResult, Progress } from './check.ts';

/** One check per worker. Transfers the sample pixel buffers; pass disposable grayscale arrays. */
export async function runBrowserCheck(request: CheckRequest, onProgress?: (p: Progress) => void, signal?: AbortSignal) {
  signal?.throwIfAborted();
  const worker = new Worker(new URL('./browserCheck.worker.ts', import.meta.url), { type: 'module' });
  let onAbort: (() => void) | undefined;
  try {
    return await new Promise<CheckResult>((resolve, reject) => {
      onAbort = () => reject(signal?.reason);
      signal?.addEventListener('abort', onAbort, { once: true });
      worker.onerror = e => reject(new Error(e.message));
      worker.onmessageerror = () => reject(new Error('Could not read coverage check result'));
      worker.onmessage = ({ data }: MessageEvent<CheckReply>) => {
        if (data.type === 'result') resolve(data.result);
        else if (data.type === 'error') reject(new Error(data.message));
        else onProgress?.(data.progress);
      };
      const buffers = request.samples.map(s => s.image.data.buffer).filter(b => b instanceof ArrayBuffer);
      worker.postMessage(request, [...new Set(buffers)]);
    });
  } finally {
    if (onAbort) signal?.removeEventListener('abort', onAbort);
    worker.terminate();
  }
}
