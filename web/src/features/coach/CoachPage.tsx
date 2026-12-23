import React, { useMemo, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { CheckCircle2, FileText, Flame, Loader2, Mic, Plug, Plus, Search, Sparkles } from 'lucide-react';
import { CopyText } from '@/components/CopyText';
import { useRehearsal } from '@/features/report/useRehearsal';
import { Transcript } from '@/features/report/Transcript';
import { api } from '@/lib/api';
import { clock, dayAndTime, errorText } from '@/lib/format';
import { rehearsalsApi, type Feedback, type Rehearsal, type RehearsalSummary } from '@/lib/rehearsals';
import { STATUS_TEXT } from '@/lib/take';
import { Insights } from './Insights';

/** Your takes on the left, the conversation about one of them in the middle, its numbers on the right. */
export function CoachPage() {
  const [params, setParams] = useSearchParams();
  const list = useQuery({ queryKey: ['rehearsals', ''], queryFn: () => rehearsalsApi.list() });
  const takes = list.data?.rehearsals ?? [];
  const id = params.get('take') ?? (takes.find(t => t.status === 'done') ?? takes[0])?.id;
  const { data: r, error } = useRehearsal(id);

  if (list.error) return <p className="p-6" role="alert">{errorText(list.error)}</p>;
  if (!list.data) return <p className="p-6 text-neutral-400" role="status">Loading…</p>;
  if (!takes.length) return <FirstVisit />;
  return (
    <div className="flex min-h-full flex-col lg:grid lg:h-full lg:grid-cols-[260px_minmax(0,1fr)] lg:grid-rows-[minmax(0,1fr)] xl:grid-cols-[280px_minmax(0,1fr)]">
      <TakeList takes={takes} selected={id} onSelect={take => setParams({ take })} />
      <div className="relative min-w-0 lg:overflow-y-auto xl:grid xl:grid-cols-[minmax(0,1fr)_340px] xl:grid-rows-[minmax(0,1fr)] xl:overflow-hidden">
        <section className="relative min-w-0 xl:overflow-y-auto" aria-label="Coaching">
          {error ? <p className="p-6" role="alert">{errorText(error)}</p> : r && <Conversation key={r.id} r={r} />}
        </section>
        {r?.analysis && (
          <aside className="relative border-t border-white/10 bg-panel/50 xl:overflow-y-auto xl:border-l xl:border-t-0" aria-label="Insights">
            <Insights r={r} />
          </aside>
        )}
      </div>
    </div>
  );
}

function TakeList({ takes, selected, onSelect }: { takes: RehearsalSummary[]; selected?: string; onSelect: (id: string) => void }) {
  const [q, setQ] = useState('');
  const shown = takes.filter(t => t.title.toLowerCase().includes(q.trim().toLowerCase()));
  return (
    <aside className="flex flex-col gap-3 border-b border-white/10 bg-panel/50 p-4 lg:min-h-0 lg:border-b-0 lg:border-r" aria-label="Your takes">
      <Link to="/rehearse" className="btn btn-primary">
        <Plus className="h-4 w-4" /> New take
      </Link>
      {/* A phone has no room for the list. */}
      <select className="field !mt-0 lg:hidden" aria-label="Take" value={selected} onChange={e => onSelect(e.target.value)}>
        {takes.map(t => (
          <option key={t.id} value={t.id}>
            {t.title}
          </option>
        ))}
      </select>
      <div className="relative hidden lg:block">
        <Search className="pointer-events-none absolute left-3 top-3 h-4 w-4 text-neutral-500" aria-hidden />
        <input className="field !mt-0 pl-9" type="search" placeholder="Search takes" aria-label="Search takes" value={q} onChange={e => setQ(e.target.value)} />
      </div>
      <ul className="-mx-1 hidden min-h-0 flex-1 space-y-1 overflow-y-auto px-1 lg:block">
        {shown.map(t => (
          <li key={t.id}>
            <button
              onClick={() => onSelect(t.id)}
              aria-current={t.id === selected}
              className={`flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left ${t.id === selected ? 'bg-purple-600/20' : 'hover:bg-white/5'}`}
            >
              <span className="min-w-0 flex-1">
                <span className="block truncate text-sm font-semibold">{t.title}</span>
                <span className="block text-xs text-neutral-400">{t.status === 'done' ? dayAndTime(t.created_at) : STATUS_TEXT[t.status]}</span>
              </span>
              {t.overall_score != null && <span className="text-sm font-bold tabular-nums text-neutral-300">{Math.round(t.overall_score)}</span>}
            </button>
          </li>
        ))}
        {!shown.length && <li className="px-3 py-6 text-center text-sm text-neutral-400">No take has that name.</li>}
      </ul>
    </aside>
  );
}

function Conversation({ r }: { r: Rehearsal }) {
  return (
    <div className="mx-auto flex max-w-3xl flex-col gap-6 p-4 sm:p-6">
      <header className="flex flex-wrap items-center justify-between gap-3">
        <div className="min-w-0">
          <h1 className="truncate !text-xl">{r.title}</h1>
          <p className="hint">
            {dayAndTime(r.created_at)}, {clock(r.duration_sec)} long
          </p>
        </div>
        {r.analysis && (
          <div className="flex flex-wrap gap-2">
            <Link to={`/report/${r.id}`} className="btn">
              <FileText className="h-4 w-4" /> Full report
            </Link>
            <Link to={`/hot-seat?take=${r.id}`} className="btn">
              <Flame className="h-4 w-4" /> Hot seat
            </Link>
          </div>
        )}
      </header>

      {!r.analysis ? (
        <div className="card flex items-center gap-3" role="status">
          {r.status === 'processing' && <Loader2 className="h-5 w-5 animate-spin text-purple-400" />}
          {r.status === 'processing' ? 'Analysing this take. It takes a few seconds.' : (r.error ?? 'This take was not analysed.')}
          {r.status === 'failed' && (
            <Link className="link" to={`/report/${r.id}`}>
              See what to do
            </Link>
          )}
        </div>
      ) : (
        <>
          <div className="self-end sm:max-w-[88%]">
            <p className="mb-1.5 text-right text-xs font-medium text-neutral-400">You pitched</p>
            <div className="rounded-2xl rounded-tr-md border border-purple-500/30 bg-purple-600/15 px-4 py-3">
              <Transcript r={r} clamp />
            </div>
          </div>
          {r.feedback ? <Reply r={r} f={r.feedback} /> : <NotCoached r={r} />}
        </>
      )}
    </div>
  );
}

function Reply({ r, f }: { r: Rehearsal; f: Feedback }) {
  return (
    <div className="sm:max-w-[94%]" data-testid="coach-reply">
      <p className="mb-1.5 flex items-center gap-1.5 text-xs font-medium text-purple-300">
        <Sparkles className="h-3.5 w-3.5" aria-hidden /> {f.source ?? 'Your coach'}
      </p>
      <div className="card space-y-5 rounded-tl-md">
        <p className="leading-relaxed">{f.summary}</p>
        {f.priorities.length > 0 && (
          <div>
            <h2 className="mb-2">Fix these first</h2>
            <ol className="space-y-2">
              {f.priorities.map((p, i) => (
                <li key={i} className="well flex gap-3">
                  <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-purple-600/25 text-xs font-bold text-purple-300">{i + 1}</span>
                  <div>
                    <p className="font-semibold">{p.title}</p>
                    <p className="mt-0.5 text-sm text-neutral-300">{p.detail}</p>
                  </div>
                </li>
              ))}
            </ol>
          </div>
        )}
        {f.rewrite && (
          <div>
            <h2 className="mb-2">Say it like this</h2>
            <p className="text-sm text-neutral-500 line-through">{f.rewrite.original}</p>
            <p className="mt-1.5 font-medium leading-relaxed text-purple-200">{f.rewrite.improved}</p>
          </div>
        )}
        {f.strengths.length > 0 && (
          <div>
            <h2 className="mb-2">Keep doing</h2>
            <ul className="space-y-1.5 text-sm text-neutral-300">
              {f.strengths.map((s, i) => (
                <li key={i} className="flex gap-2">
                  <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" aria-hidden /> {s}
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
      <Link to={r.deck_id ? `/rehearse?deck=${r.deck_id}` : '/rehearse'} className="btn btn-primary mt-4">
        <Mic className="h-4 w-4" /> Try it again
      </Link>
    </div>
  );
}

function NotCoached({ r }: { r: Rehearsal }) {
  const { data } = useQuery({ queryKey: ['connections'], queryFn: api.connections });
  const connected = !!data?.apps.length;
  const names = useMemo(() => [...new Set(data?.apps.map(a => a.app))].join(' or '), [data]);
  return (
    <div className="card space-y-4 border-purple-500/40 sm:max-w-[94%]" data-testid="ask-coach">
      <div className="flex gap-3">
        <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-purple-600/20 text-purple-300">
          <Sparkles className="h-5 w-5" aria-hidden />
        </span>
        <div>
          <h2>{connected ? 'Ask your coach about this take' : 'Connect a coach first'}</h2>
          <p className="hint mt-0.5">
            {connected
              ? `Say this in ${names}, typed or by voice. The answer is saved here by itself.`
              : 'Claude, ChatGPT or Gemini reads this take, coaches you and saves its advice here.'}
          </p>
        </div>
      </div>
      {data && !connected && (
        <Link to="/settings/apps" className="btn btn-primary">
          <Plug className="h-4 w-4" /> Connect an app
        </Link>
      )}
      {connected && <CopyText label="ask for coaching" text={`Coach me on my take “${r.title}” in Pitch Coach.`} />}
    </div>
  );
}

function FirstVisit() {
  const steps = [
    { icon: Plug, title: 'Connect your coach', text: 'Claude, ChatGPT or Gemini reads your takes and coaches you.', to: '/settings/apps', action: 'Connect an app' },
    { icon: Mic, title: 'Record a take', text: 'With your slides or without. One rough minute is enough.', to: '/rehearse', action: 'Start rehearsing' },
    { icon: Sparkles, title: 'Get your feedback', text: 'Fillers, pace, pauses and tone at once, then advice from your coach.', to: '/practice', action: 'Try the live readings' },
  ];
  return (
    <div className="mx-auto flex min-h-full max-w-5xl flex-col justify-center gap-8 p-4 py-10 sm:p-8">
      <header className="text-center">
        <img src="/icon.svg" alt="" className="mx-auto mb-5 h-16 w-16" />
        <h1 className="!text-3xl">What pitch would you like to practice?</h1>
        <p className="mx-auto mt-2 max-w-lg text-neutral-400">Record it, see exactly how it sounded, and let your AI coach tell you what to fix.</p>
      </header>
      <ol className="grid gap-4 md:grid-cols-3">
        {steps.map(({ icon: Icon, ...s }, i) => (
          <li key={s.to} className="card flex flex-col gap-3">
            <span className="flex h-11 w-11 items-center justify-center rounded-xl bg-purple-600/20 text-purple-300">
              <Icon className="h-5 w-5" aria-hidden />
            </span>
            <div className="flex-1">
              <h2>
                {i + 1}. {s.title}
              </h2>
              <p className="hint mt-1">{s.text}</p>
            </div>
            <Link to={s.to} className={`btn ${i === 1 ? 'btn-primary' : ''}`}>
              {s.action}
            </Link>
          </li>
        ))}
      </ol>
    </div>
  );
}
