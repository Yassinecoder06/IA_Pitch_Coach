import React from 'react';
import { useSensors } from '@/stores/sensors';
import type { Game, GameId, PausePower, PitchSurfer } from './games';

/** One visual per game; each reads the game's state (and the live sensors for context). */
export function GameVisual({ id, game }: { id: GameId; game: Game<any> }) {
  switch (id) {
    case 'pitch_surfer':
      return <SurferView g={game as PitchSurfer} />;
    case 'pause_power':
      return <PauseView g={game as PausePower} />;
  }
}

function SurferView({ g }: { g: PitchSurfer }) {
  const trail = useSensors(s => s.voice?.pitchTrail ?? []);
  const W = 600;
  const H = 300;
  const voiced = trail.filter(v => v > 0);
  const mean = voiced.length ? voiced.reduce((a, b) => a + b, 0) / voiced.length : 180;
  // The wave is your own pitch over the last 3 s; the sea level rises when you go flat.
  const pts = trail.map((v, i) => `${(i / Math.max(1, trail.length - 1)) * W},${v > 0 ? H / 2 - ((v - mean) / mean) * 260 : H / 2}`);
  const sea = H - g.state.altitude * (H - 40);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="h-full w-full" role="img" aria-label={`Height above the water ${Math.round(g.state.altitude * 100)}%`} data-testid="surfer">
      <polyline points={pts.join(' ')} fill="none" stroke="var(--viz-series-2)" strokeWidth={3} strokeLinejoin="round" />
      <rect x={0} y={sea} width={W} height={H - sea} fill="var(--viz-series-1)" opacity={0.35} />
      <circle cx={W - 60} cy={sea - 14} r={14} fill="var(--viz-text)" />
      <text x={12} y={24} fontSize={14} fill="var(--viz-text-2)">
        Went under {g.state.wipeouts} times
      </text>
    </svg>
  );
}

function PauseView({ g }: { g: PausePower }) {
  const { phase, pauseMs, hits, misses } = g.state;
  return (
    <div className={`flex h-full flex-col items-center justify-center gap-4 px-4 text-center ${phase === 'cue' ? 'bg-amber-500/20' : ''}`} data-testid="pause">
      <p className={`text-[clamp(3rem,10vw,7rem)] font-extrabold leading-none ${phase === 'cue' ? 'text-amber-300' : phase === 'pausing' ? 'text-sky-300' : 'text-neutral-400'}`}>
        {phase === 'cue' ? 'Pause' : phase === 'pausing' ? `${(pauseMs / 1000).toFixed(1)} s` : 'Keep talking'}
      </p>
      <p>
        Aim for {g.window[0]} to {g.window[1]} seconds. {hits} good, {misses} missed.
      </p>
    </div>
  );
}
