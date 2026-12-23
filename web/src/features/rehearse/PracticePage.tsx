import { useState } from 'react';
import { Link } from 'react-router-dom';
import { Play, Square } from 'lucide-react';
import { PageHeader } from '@/components/PageHeader';
import type { SessionResult } from '@/lib/sensors/session';
import { clock, count } from '@/lib/format';
import { PROMPTS } from '@/features/arcade/games';
import { Hud } from './components/Hud';
import { useTake } from './useTake';

/** Free practice with live readings. Nothing is recorded or sent. */
export function PracticePage() {
  const [summary, setSummary] = useState<SessionResult | null>(null);
  const { phase, error, start, stop } = useTake();
  const live = phase === 'live';
  const [prompt, setPrompt] = useState(() => Math.floor(Math.random() * PROMPTS.length));

  return (
    <div className="page">
      <PageHeader title="Live practice" hint="Warm up with live readings of your voice. Nothing here is recorded or sent.">
        {live && <span className="chip bg-rose-500/15 text-rose-300"><span className="h-2 w-2 rounded-full bg-rose-500" aria-hidden /> Live</span>}
        {live ? (
          <button className="btn btn-stop" onClick={async () => setSummary(await stop())}>
            <Square className="h-4 w-4" /> Stop
          </button>
        ) : (
          <button
            className="btn btn-primary"
            disabled={phase === 'starting'}
            onClick={() => {
              setSummary(null);
              void start();
            }}
          >
            <Play className="h-4 w-4" /> {phase === 'starting' ? 'Starting…' : 'Start practice'}
          </button>
        )}
      </PageHeader>
      {error && <p role="alert" className="rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">{error}</p>}
      {summary && (
        <div className="card flex flex-wrap items-center justify-between gap-4 border-purple-500/40" data-testid="practice-summary">
          <p>
            You practised for <strong>{clock(summary.seconds)}</strong>
{' '}
            with <strong>{count(summary.pauses, 'pause')}</strong>.
          </p>
          <Link to="/rehearse" className="btn">
            Record it for a full report
          </Link>
        </div>
      )}
      <div className="card flex min-h-[260px] flex-col items-center justify-center gap-5 text-center">
        <p className="max-w-2xl text-2xl font-bold leading-snug sm:text-3xl">{PROMPTS[prompt]}</p>
        <button className="btn" onClick={() => setPrompt((prompt + 1) % PROMPTS.length)}>
          Another question
        </button>
      </div>
      <Hud />
    </div>
  );
}
