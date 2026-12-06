import { checkSamples, type CheckReply, type CheckRequest } from './check.ts';

const reply = (message: CheckReply) => self.postMessage(message);
self.onmessage = ({ data }: MessageEvent<CheckRequest>) => {
  try {
    const result = checkSamples(data, progress => reply({ type: 'progress', progress }));
    reply({ type: 'result', result });
  } catch (err) {
    reply({ type: 'error', message: err instanceof Error ? err.message : String(err) });
  }
};
