import React from 'react';
import { CheckCircle2, Circle } from 'lucide-react';
import { RadarChart, ScoreRing } from '@/components/ui/charts';
import { count } from '@/lib/format';
import type { Rehearsal } from '@/lib/rehearsals';
import { CRITERIA } from '@/lib/types';

const PARTS = { hook: 'Hook', problem: 'Problem', solution: 'Solution', market: 'Market', traction: 'Traction', ask: 'The ask' };

/** The numbers of one take, next to the conversation about it. */
export function Insights({ r }: { r: Rehearsal }) {
  const a = r.analysis!;
  const card = r.feedback?.scorecard;
  const wpm = Math.round(a.pace.wpm);
  const overall = r.overall_score;
  return (
    <div className="space-y-4 p-4">
      <div className="card flex items-center gap-4">
        <ScoreRing value={overall} testId="overall-score" />
        <div>
          <h2>{overall == null ? 'No score yet' : overall >= 80 ? 'Ready for investors' : overall >= 65 ? 'Solid, keep polishing' : 'Needs more practice'}</h2>
          <p className="hint mt-0.5">{card ? 'Delivery and content together' : 'Delivery only, until your coach scores the content'}</p>
        </div>
      </div>

      <section className="card space-y-4">
        <h2>Delivery</h2>
        <div>
          <div className="flex justify-between text-sm">
            <span className="text-neutral-400">Pace</span>
            <span className="font-semibold tabular-nums">{wpm} words a minute</span>
          </div>
          {/* 60 to 220 words a minute, with the 130 to 160 target marked. */}
          <div className="relative mt-2 h-2 rounded-full bg-white/10" aria-hidden>
            <span className="absolute inset-y-0 rounded-full bg-emerald-500/50" style={{ left: '43.75%', width: '18.75%' }} />
            <span className="absolute -top-1 h-4 w-1.5 -translate-x-1/2 rounded-full bg-white" style={{ left: `${Math.min(100, Math.max(0, ((wpm - 60) / 160) * 100))}%` }} />
          </div>
          <p className="mt-1.5 text-xs text-neutral-400">Aim for 130 to 160, the green part.</p>
        </div>
        <dl className="grid grid-cols-2 gap-2">
          <Fact label="Fillers" value={String(a.fillers.count)} note={`${a.fillers.per_minute} a minute`} />
          <Fact label="Good pauses" value={String(a.pauses.strategic)} note={`${count(a.pauses.hesitation, 'hesitation')}`} />
          <Fact label="Voice" value={a.prosody.monotone ? 'Flat' : 'Lively'} note={`${a.prosody.range_st} semitones`} />
          <Fact label="Longest pause" value={`${a.pauses.longest.toFixed(1)} s`} note={count(a.pauses.count, 'pause')} />
        </dl>
      </section>

      {card && (
        <section className="card">
          <h2>Pitch rubric, out of 10</h2>
          <RadarChart title="Pitch rubric, six marks out of 10" data={CRITERIA.map(d => ({ label: d[0].toUpperCase() + d.slice(1), value: Math.round(card[d]?.score ?? 0) }))} />
        </section>
      )}
      {card?.checklist && (
        <section className="card">
          <h2 className="mb-3">What your pitch covers</h2>
          <ul className="grid grid-cols-2 gap-x-3 gap-y-2 text-sm">
            {(Object.keys(PARTS) as (keyof typeof PARTS)[]).map(k => {
              const there = card.checklist![k];
              return (
                <li key={k} className={`flex items-center gap-2 ${there ? '' : 'text-neutral-500'}`}>
                  {there ? <CheckCircle2 className="h-4 w-4 text-emerald-400" aria-hidden /> : <Circle className="h-4 w-4" aria-hidden />}
                  {PARTS[k]}
                  {!there && <span className="sr-only">missing</span>}
                </li>
              );
            })}
          </ul>
        </section>
      )}
    </div>
  );
}

function Fact({ label, value, note }: { label: string; value: string; note: string }) {
  return (
    <div className="well">
      <dt className="text-xs text-neutral-400">{label}</dt>
      <dd className="mt-0.5 text-lg font-bold leading-tight">{value}</dd>
      <dd className="text-xs text-neutral-400">{note}</dd>
    </div>
  );
}
