import { startPcmRecorder, PCM_SAMPLE_RATE, type PcmRecorder } from '@/audio/pcmRecorder';
import { VoiceTracker, type VoiceSnapshot } from './audio/voiceTracker';

export interface SensorFrame {
  voice?: VoiceSnapshot;
}

export interface SessionResult {
  /** The recording; null unless `record` was set. */
  audio: Blob | null;
  seconds: number;
  pauses: number;
}

function micError(e: unknown): string {
  const name = e instanceof DOMException ? e.name : '';
  if (name === 'NotAllowedError') return "The microphone is blocked. Allow it for this site in the browser's address bar, then start again.";
  if (name === 'NotFoundError' || name === 'OverconstrainedError') return 'No microphone was found.';
  if (name === 'NotReadableError') return 'Another app is using the microphone. Close it, then start again.';
  return e instanceof Error ? e.message : String(e);
}

/** Owns the microphone for one run: live voice readings, and the recording of a take. */
export class SensorSession {
  private voice = new VoiceTracker(PCM_SAMPLE_RATE);
  private recorder: PcmRecorder | null = null;
  private startedAt = 0;

  constructor(private readonly onFrame: (frame: SensorFrame) => void, private readonly record = false) {}

  async start(): Promise<void> {
    try {
      this.recorder = await startPcmRecorder(frame => this.onFrame({ voice: this.voice.pushInt16(new Int16Array(frame)) }), this.record);
    } catch (e) {
      throw new Error(micError(e));
    }
    this.startedAt = performance.now();
  }

  /** Seconds since start(). */
  get elapsed(): number {
    return (performance.now() - this.startedAt) / 1000;
  }

  async stop(): Promise<SessionResult> {
    const seconds = this.elapsed;
    const audio = (await this.recorder?.stop()) ?? null;
    this.recorder = null;
    return { audio, seconds, pauses: this.voice.snapshot.pauseCount };
  }
}
