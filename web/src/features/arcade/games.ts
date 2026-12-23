/**
 * Drill logic. Pure state machines: the UI feeds them sensor readings
 * every animation frame and renders their state, tests feed them scripted inputs.
 */
import type { VoiceSnapshot } from '@/lib/sensors/audio/voiceTracker';

export type GameId = 'pitch_surfer' | 'pause_power';
export type Difficulty = 'easy' | 'medium' | 'hard';

export interface FrameInput {
  dt: number; // seconds since the previous frame
  voice?: VoiceSnapshot;
}

export interface Game<S> {
  readonly duration: number; // seconds
  state: S;
  elapsed: number;
  step(input: FrameInput): void;
  get score(): number;
  get done(): boolean;
  stats(): Record<string, number>;
}

abstract class Timed<S> implements Game<S> {
  elapsed = 0;
  constructor(readonly duration: number, public state: S) {}
  step(input: FrameInput) {
    if (this.done) return;
    const dt = Math.min(input.dt, 0.5); // a hidden tab must not award points for the gap
    this.elapsed = Math.min(this.duration, this.elapsed + dt);
    this.update({ ...input, dt });
  }
  protected abstract update(input: FrameInput): void;
  abstract get score(): number;
  abstract stats(): Record<string, number>;
  get done() {
    return this.elapsed >= this.duration;
  }
}

const pick = <T,>(d: Difficulty, easy: T, medium: T, hard: T) => (d === 'easy' ? easy : d === 'medium' ? medium : hard);
const clamp = (v: number, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v));

/* ---------- Pitch Surfer: vocal variety keeps you on the wave; monotone sinks you ---------- */
export class PitchSurfer extends Timed<{ altitude: number; onWave: number; wipeouts: number; points: number }> {
  private target: number;
  constructor(d: Difficulty) {
    super(pick(d, 45, 60, 75), { altitude: 0.5, onWave: 0, wipeouts: 0, points: 0 });
    this.target = pick(d, 3, 5, 7); // semitones of range that hold altitude steady
  }
  protected update({ dt, voice }: FrameInput) {
    const s = this.state;
    if (voice?.speaking && voice.pitchRangeSt > 0) {
      s.altitude += clamp((voice.pitchRangeSt - this.target) / this.target, -1, 1) * 0.4 * dt;
    } else {
      s.altitude -= 0.08 * dt; // silence slowly loses the wave
    }
    if (s.altitude <= 0) {
      s.wipeouts += 1;
      s.altitude = 0.35; // back on the board
    }
    s.altitude = clamp(s.altitude);
    if (s.altitude > 0.3 && voice?.speaking) {
      s.onWave += dt;
      s.points += dt * 10 * (1 + s.altitude);
    }
  }
  get score() {
    return Math.round(this.state.points);
  }
  stats() {
    return { seconds_on_wave: Math.round(this.state.onWave), wipeouts: this.state.wipeouts };
  }
}

/* ---------- Pause Power: hold a deliberate pause on cue, then carry on ---------- */
type PausePhase = 'talk' | 'cue' | 'pausing' | 'resume';
export class PausePower extends Timed<{ phase: PausePhase; cues: number; hits: number; misses: number; points: number; pauseMs: number; untilCue: number }> {
  readonly window: [number, number]; // accepted pause length in seconds
  private cueTimeout = 3;
  private sinceCue = 0;
  constructor(d: Difficulty, private readonly random: () => number = Math.random) {
    super(pick(d, 45, 60, 75), { phase: 'talk', cues: 0, hits: 0, misses: 0, points: 0, pauseMs: 0, untilCue: 6 });
    this.window = pick(d, [0.8, 3], [1, 2.5], [1.5, 2]) as [number, number];
  }
  protected update({ dt, voice }: FrameInput) {
    const s = this.state;
    const speaking = !!voice?.speaking;
    switch (s.phase) {
      case 'talk':
        if (speaking) s.untilCue -= dt; // cues only interrupt actual speech
        if (s.untilCue <= 0) {
          s.phase = 'cue';
          s.cues += 1;
          this.sinceCue = 0;
        }
        break;
      case 'cue':
        this.sinceCue += dt;
        if (!speaking) {
          s.phase = 'pausing';
          s.pauseMs = 0;
        } else if (this.sinceCue > this.cueTimeout) {
          this.miss();
        }
        break;
      case 'pausing':
        if (!speaking) {
          s.pauseMs += dt * 1000;
          if (s.pauseMs / 1000 > this.window[1] + 1) this.miss(); // lost the thread
        } else {
          const len = s.pauseMs / 1000;
          if (len >= this.window[0] && len <= this.window[1]) {
            s.hits += 1;
            s.points += 100;
            s.phase = 'resume';
            this.next();
          } else this.miss();
        }
        break;
      case 'resume':
        s.phase = 'talk';
        break;
    }
  }
  private miss() {
    this.state.misses += 1;
    this.state.phase = 'talk';
    this.next();
  }
  private next() {
    this.state.untilCue = 4 + this.random() * 5;
  }
  get score() {
    return this.state.points;
  }
  stats() {
    return { cues: this.state.cues, hits: this.state.hits, misses: this.state.misses };
  }
}

export interface GameInfo {
  id: GameId;
  title: string;
  skill: string;
  how: string;
  create: (d: Difficulty) => Game<any>;
}

export const GAMES: Record<GameId, GameInfo> = {
  pitch_surfer: {
    id: 'pitch_surfer', title: 'Pitch Surfer', skill: 'Vocal variety',
    how: 'Talk with an expressive voice to stay above the water. A flat voice sinks you.',
    create: d => new PitchSurfer(d),
  },
  pause_power: {
    id: 'pause_power', title: 'Pause Power', skill: 'Strategic pauses',
    how: 'Keep talking. When the screen says Pause, stop for a beat, then carry on.',
    create: d => new PausePower(d),
  },
};

export const PROMPTS = [
  'Explain your product to a smart 12-year-old.',
  'Why is now the right time for your company?',
  'Describe the moment a customer realised they needed you.',
  'What would you do with an extra million dollars tomorrow?',
  'Pitch your favourite city as if it were a startup.',
  'What is the biggest myth in your industry?',
  'Tell the story of your first paying customer.',
];
