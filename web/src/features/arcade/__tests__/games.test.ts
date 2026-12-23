import { describe, expect, it } from 'vitest';
import { PausePower, PitchSurfer } from '../games';
import type { VoiceSnapshot } from '@/lib/sensors/audio/voiceTracker';

const voice = (over: Partial<VoiceSnapshot>): VoiceSnapshot => ({
  f0: 180, pitchRangeSt: 5, monotone: false, levelDb: -20, energyRangeDb: 10, speaking: true, silenceMs: 0, pauseCount: 0, pitchTrail: [], ...over,
});

function run(game: { step: (i: any) => void; done: boolean }, frame: (t: number) => any, seconds: number, dt = 0.1) {
  for (let t = 0; t < seconds && !game.done; t += dt) game.step({ dt, ...frame(t) });
}

it('caps a long frame gap so a hidden tab does not finish the drill', () => {
  const g = new PitchSurfer('easy');
  g.step({ dt: 60 });
  expect(g.elapsed).toBe(0.5);
});

describe('Pitch Surfer', () => {
  it('rewards an expressive voice and wipes out a monotone one', () => {
    const lively = new PitchSurfer('medium');
    run(lively, () => ({ voice: voice({ pitchRangeSt: 9 }) }), 20);
    const flat = new PitchSurfer('medium');
    run(flat, () => ({ voice: voice({ pitchRangeSt: 1, monotone: true }) }), 20);
    expect(lively.score).toBeGreaterThan(flat.score);
    expect(flat.state.wipeouts).toBeGreaterThan(0);
    expect(lively.state.wipeouts).toBe(0);
  });
});

describe('Pause Power', () => {
  it('scores a pause of the right length after the cue and misses a rushed one', () => {
    const g = new PausePower('medium', () => 0); // next cue after exactly 4 s of speech
    run(g, () => ({ voice: voice({ speaking: true }) }), 6.05); // first cue at 6 s
    expect(g.state.phase).toBe('cue');
    run(g, () => ({ voice: voice({ speaking: false }) }), 1.5);
    g.step({ dt: 0.1, voice: voice({ speaking: true }) });
    expect(g.state.hits).toBe(1);

    run(g, () => ({ voice: voice({ speaking: true }) }), 4.1); // next cue
    run(g, () => ({ voice: voice({ speaking: false }) }), 0.3); // too short
    g.step({ dt: 0.1, voice: voice({ speaking: true }) });
    expect(g.state.misses).toBe(1);
    expect(g.score).toBe(100);
  });
});
