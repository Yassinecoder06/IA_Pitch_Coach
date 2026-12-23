import workletUrl from './pcm-worklet.ts?worker&url';

export const PCM_SAMPLE_RATE = 16000;

export interface PcmRecorder {
  /** Stops capture, releases the mic and resolves with the recording (null unless `record` was set). */
  stop: () => Promise<Blob | null>;
}

/** Opens the microphone, hands 16 kHz mono PCM16 frames to `onFrame`, and optionally records it compressed. */
export async function startPcmRecorder(onFrame: (frame: ArrayBuffer) => void, record = false): Promise<PcmRecorder> {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
  });
  const ctx = new AudioContext();
  try {
    return await capture(stream, ctx, onFrame, record);
  } catch (e) { // never leave the microphone on behind an error
    stream.getTracks().forEach(track => track.stop());
    void ctx.close();
    throw e;
  }
}

async function capture(stream: MediaStream, ctx: AudioContext, onFrame: (frame: ArrayBuffer) => void, record: boolean): Promise<PcmRecorder> {
  await ctx.audioWorklet.addModule(workletUrl);

  const source = ctx.createMediaStreamSource(stream);
  // No outputs: the node is pulled by its input alone, so it never needs to reach the speakers.
  const node = new AudioWorkletNode(ctx, 'pcm-capture', { numberOfInputs: 1, numberOfOutputs: 0 });

  node.port.onmessage = (event: MessageEvent<ArrayBuffer>) => {
    onFrame(event.data);
  };

  source.connect(node);

  await ctx.resume(); // iOS starts it suspended when the permission prompt broke the tap

  const parts: Blob[] = [];
  const recorder = record ? new MediaRecorder(stream, { audioBitsPerSecond: 48_000 }) : null;
  if (recorder) {
    recorder.ondataavailable = e => e.data.size && parts.push(e.data);
    recorder.start(1000); // a chunk a second, so a crash of the recorder loses at most the last one
  }

  return {
    stop: async () => {
      if (recorder && recorder.state !== 'inactive') {
        await new Promise<void>(done => {
          recorder.onstop = () => done();
          recorder.stop();
        });
      }
      source.disconnect();
      node.port.onmessage = null;
      stream.getTracks().forEach(track => track.stop());
      if (ctx.state !== 'closed') await ctx.close();
      return recorder && parts.length ? new Blob(parts, { type: recorder.mimeType }) : null;
    },
  };
}
