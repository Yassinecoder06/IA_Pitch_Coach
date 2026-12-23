import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { useQueryClient } from '@tanstack/react-query';
import { Play, RotateCcw, Trophy } from 'lucide-react';
import { PageHeader } from '@/components/PageHeader';
import { Choices } from '@/components/ui/Choices';
import { arcadeApi } from '@/lib/arcade';
import { useSensors } from '@/stores/sensors';
import { useTake } from '@/features/rehearse/useTake';
import { errorText } from '@/lib/format';
import { toast } from '@/stores/toast';
import { GAMES, PROMPTS, type Difficulty, type Game, type GameId } from './games';
import { GameVisual } from './visuals';

type Phase = 'setup' | 'countdown' | 'playing' | 'over';

export function GamePage() {
  const { gameId = '' } = useParams();
  const info = GAMES[gameId as GameId];
  const qc = useQueryClient();
  const take = useTake();
  const [difficulty, setDifficulty] = useState<Difficulty>('medium');
  const [phase, setPhase] = useState<Phase>('setup');
  const [count, setCount] = useState(3);
  const [, setTick] = useState(0); // re-render every frame while playing
  const [result, setResult] = useState<{ score: number; best: boolean; previous: number | null; stats: Record<string, number> } | null>(null);
  const game = useRef<Game<any> | null>(null);
  const prompt = useMemo(() => PROMPTS[Math.floor(Math.random() * PROMPTS.length)], [phase === 'setup']); // eslint-disable-line react-hooks/exhaustive-deps

  // Animation loop: feed the drill from the sensor store.
  useEffect(() => {
    if (phase !== 'playing') return;
    let raf = 0;
    let last = performance.now();
    const loop = (now: number) => {
      const s = useSensors.getState();
      const g = game.current!;
      g.step({
        dt: (now - last) / 1000,
        voice: s.voice,
      });
      last = now;
      setTick(t => t + 1);
      if (g.done) void finish();
      else raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [phase]); // eslint-disable-line react-hooks/exhaustive-deps

  if (!info) return <p className="p-6" role="alert">There is no such game. <Link className="link" to="/arcade">See all games</Link></p>;

  async function start() {
    game.current = info.create(difficulty);
    setResult(null);
    if (!(await take.start())) return;
    setPhase('countdown');
    for (let i = 3; i > 0; i--) {
      setCount(i);
      await new Promise(r => setTimeout(r, 1000));
    }
    setPhase('playing');
  }

  async function finish() {
    setPhase('over');
    const g = game.current!;
    await take.stop();
    try {
      const res = await arcadeApi.record({ game: info.id, difficulty, score: g.score, stats: g.stats() });
      setResult({ score: g.score, best: res.personal_best, previous: res.previous_best, stats: g.stats() });
      qc.invalidateQueries({ queryKey: ['arcade'] });
    } catch (e) {
      toast(`Your score was not saved. ${errorText(e)}`, 'error');
      setResult({ score: g.score, best: false, previous: null, stats: g.stats() });
    }
  }

  const g = game.current;
  const left = g ? Math.max(0, Math.ceil(g.duration - g.elapsed)) : 0;

  const setup = phase === 'setup';
  return (
    <div className="page">
      <PageHeader title={info.title} hint={info.how} back={{ to: '/arcade', label: 'Arcade' }}>
        {phase === 'playing' && g && (
          <dl className="flex gap-6 text-right">
            <div>
              <dt className="text-xs text-neutral-400">Time left</dt>
              <dd className="text-3xl font-extrabold tabular-nums" data-testid="game-time">{left}</dd>
            </div>
            <div>
              <dt className="text-xs text-neutral-400">Score</dt>
              <dd className="text-3xl font-extrabold tabular-nums text-purple-300" data-testid="game-score">{Math.round(g.score)}</dd>
            </div>
          </dl>
        )}
      </PageHeader>

      <div className="card flex h-[min(520px,64dvh)] min-h-[380px] flex-col overflow-hidden !p-0" data-testid="game-stage">
        {(phase === 'countdown' || phase === 'playing') && (
          <p className="border-b border-white/10 px-5 py-4 text-center text-lg font-semibold">{prompt}</p>
        )}
        <div className="min-h-0 flex-1">
          {phase === 'playing' && g && <GameVisual id={info.id} game={g} />}
          {phase === 'countdown' && (
            <p className="flex h-full items-center justify-center text-[9rem] font-extrabold leading-none text-purple-300" aria-live="assertive">
              {count}
            </p>
          )}
          {setup && (
            <div className="flex h-full flex-col items-center justify-center gap-7 p-4 text-center">
              <Choices
                label="Difficulty"
                value={difficulty}
                options={[{ id: 'easy', label: 'Easy' }, { id: 'medium', label: 'Medium' }, { id: 'hard', label: 'Hard' }]}
                onChange={setDifficulty}
              />
              <button className="btn btn-primary min-h-[56px] px-10 text-lg" onClick={() => void start()} disabled={take.phase === 'starting'}>
                <Play className="h-5 w-5" /> {take.phase === 'starting' ? 'Starting…' : 'Play'}
              </button>
              {take.error ? (
                <p role="alert" className="max-w-sm text-sm font-medium text-rose-300">{take.error}</p>
              ) : (
                <p className="hint">Uses your microphone. Nothing is recorded.</p>
              )}
            </div>
          )}
          {phase === 'over' && (
            <div className="flex h-full flex-col items-center justify-center gap-4 p-4 text-center" data-testid="game-over">
              {!result ? (
                <p role="status">Saving…</p>
              ) : (
                <>
                  {result.best && (
                    <p className="flex items-center gap-2 font-semibold text-amber-300">
                      <Trophy className="h-5 w-5" aria-hidden /> New personal best
                    </p>
                  )}
                  <p className="text-7xl font-extrabold tabular-nums" data-testid="final-score">{Math.round(result.score)}</p>
                  {!result.best && result.previous != null && <p className="hint">Your best is {Math.round(result.previous)}</p>}
                  <dl className="flex flex-wrap justify-center gap-3">
                    {Object.entries(result.stats).map(([k, v]) => (
                      <div key={k} className="well min-w-[96px]">
                        <dd className="text-lg font-bold tabular-nums">{v}</dd>
                        <dt className="text-xs text-neutral-400 first-letter:uppercase">{k.replace(/_/g, ' ').replace('pct', '%')}</dt>
                      </div>
                    ))}
                  </dl>
                  <div className="flex gap-2">
                    <button onClick={() => setPhase('setup')} className="btn btn-primary">
                      <RotateCcw className="h-4 w-4" /> Play again
                    </button>
                    <Link to="/arcade" className="btn">
                      Other games
                    </Link>
                  </div>
                </>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
