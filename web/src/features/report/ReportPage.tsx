import React, { useCallback, useMemo, useRef, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { AlertTriangle, ArrowLeftRight, CheckCircle2, Info, Loader2, OctagonAlert, Play, Printer, RotateCcw, Sparkles, Trash2 } from 'lucide-react';
import { CopyText } from '@/components/CopyText';
import { PageHeader } from '@/components/PageHeader';
import { RadarChart, ScoreBars, ScoreRing, TimelineChart, type TimelinePanel } from '@/components/ui/charts';
import { SlideView } from '@/features/decks/SlideView';
import { decksApi } from '@/lib/decks';
import { clock, dayAndTime, errorText } from '@/lib/format';
import { METRIC_LABELS, rehearsalsApi, type Cue, type Feedback, type MetricKey, type Rehearsal } from '@/lib/rehearsals';
import { takeLine } from '@/lib/take';
import { CRITERIA } from '@/lib/types';
import { toast } from '@/stores/toast';
import { Transcript } from './Transcript';
import { useRehearsal } from './useRehearsal';

const STEPS: Record<string, string> = {
  saving: 'Saving the recording.',
  transcribing: 'Writing down what you said.',
  measuring: 'Measuring pace, pauses and tone.',
};
const CUE = {
  critical: { icon: OctagonAlert, tone: 'text-rose-300' },
  warn: { icon: AlertTriangle, tone: 'text-amber-300' },
  info: { icon: Info, tone: 'text-sky-300' },
};

export function ReportPage() {
  const { rehearsalId = '' } = useParams();
  const qc = useQueryClient();
  const { data: r, error } = useRehearsal(rehearsalId);

  if (error) return <p className="p-6" role="alert">{errorText(error)}</p>;
  if (!r) return <p className="p-6 text-neutral-400" role="status">Loading…</p>;
  if (r.status === 'done') return <Report r={r} />;
  return (
    <div className="flex min-h-full items-center justify-center p-4">
      {r.status === 'processing' ? (
        <div className="text-center" role="status">
          <Loader2 className="mx-auto h-10 w-10 animate-spin text-purple-400" />
          <h1 className="mt-4">Analysing your rehearsal</h1>
          <p className="hint mt-1">{STEPS[r.progress ?? ''] ?? 'Waiting for its turn.'} You can leave this page, the take is saved.</p>
        </div>
      ) : (
        <div className="card w-full max-w-lg space-y-4">
          <h1>This take was not analysed</h1>
          <p role="alert">{r.error ?? 'It was never recorded.'}</p>
          {r.has_audio && (
            <>
              <p className="hint">Your recording is safe.</p>
              <audio controls src={rehearsalsApi.audioUrl(r.id)} className="w-full" />
            </>
          )}
          <div className="flex flex-wrap gap-2">
            {r.has_audio && (
              <button
                className="btn btn-primary"
                onClick={() =>
                  rehearsalsApi
                    .retry(r.id)
                    .then(() => qc.invalidateQueries({ queryKey: ['rehearsal', r.id] }))
                    .catch(e => toast(errorText(e), 'error'))
                }
              >
                <RotateCcw className="h-4 w-4" /> Try again
              </button>
            )}
            <DeleteTake id={r.id} />
          </div>
        </div>
      )}
    </div>
  );
}

function DeleteTake({ id }: { id: string }) {
  const qc = useQueryClient();
  const navigate = useNavigate();
  return (
    <button
      className="btn btn-danger"
      onClick={async () => {
        if (!window.confirm('Delete this take, its report and its recording? This cannot be undone.')) return;
        try {
          await rehearsalsApi.remove(id);
          void qc.invalidateQueries({ queryKey: ['rehearsals'] });
          navigate('/history');
        } catch (e) {
          toast(errorText(e), 'error');
        }
      }}
    >
      <Trash2 className="h-4 w-4" /> Delete take
    </button>
  );
}

export function Report({ r, print = false }: { r: Rehearsal; print?: boolean }) {
  const qc = useQueryClient();
  const audio = useRef<HTMLAudioElement | null>(null);
  const [playhead, setPlayhead] = useState<number | null>(null);
  const a = r.analysis!;
  const f = r.feedback;
  const deck = useQuery({ queryKey: ['deck', r.deck_id], queryFn: () => decksApi.get(r.deck_id!), enabled: !!r.deck_id });
  const canPlay = r.has_audio && !print;

  const play = useCallback((t: number) => {
    if (!audio.current) return;
    audio.current.currentTime = Math.max(0, t - 0.3);
    void audio.current.play().catch(() => undefined);
  }, []);

  const panels: TimelinePanel[] = useMemo(() => {
    return [
      { key: 'wpm', label: 'Pace', unit: 'words a minute', color: 'var(--viz-series-1)', domain: [60, 220], band: [130, 160], points: a.pace.windows.map(w => ({ t: (w.start + w.end) / 2, v: w.wpm || null })) },
      { key: 'pitch', label: 'Voice', unit: 'semitones', color: 'var(--viz-series-2)', domain: [0, 14], band: [3, 14], points: a.prosody.windows.map(w => ({ t: w.t ?? w.start + 4, v: w.range_st })) },
    ];
  }, [a]);

  const scores = (Object.keys(METRIC_LABELS) as MetricKey[]).flatMap(k => (r.scores?.[k] == null ? [] : [{ key: k, label: METRIC_LABELS[k], value: r.scores[k]! }]));
  const severity = { critical: 0, warn: 1, info: 2 };
  const cues = [...r.cues].sort((x, y) => severity[x.severity] - severity[y.severity]);

  return (
    <article className={print ? 'space-y-5' : 'page'}>
      <PageHeader
        title={r.title}
        back={print ? undefined : { to: '/history', label: 'History' }}
        hint={
          <>
            {dayAndTime(r.created_at)}
            {deck.data && <>, with {print ? deck.data.title : <Link className="link" to={`/decks/${deck.data.id}`}>{deck.data.title}</Link>}</>}
          </>
        }
      >
        {!print && (
          <>
            <Link to={`/history/compare?b=${r.id}`} className="btn">
              <ArrowLeftRight className="h-4 w-4" /> Compare
            </Link>
            <Link to={`/report/${r.id}/print`} className="btn">
              <Printer className="h-4 w-4" /> Print or PDF
            </Link>
            <Link to={r.deck_id ? `/rehearse?deck=${r.deck_id}` : '/rehearse'} className="btn btn-primary">
              <RotateCcw className="h-4 w-4" /> Rehearse again
            </Link>
          </>
        )}
      </PageHeader>

      <section className="card flex flex-wrap items-center gap-x-8 gap-y-5">
        <ScoreRing value={r.overall_score} size={112} testId="score-overall" />
        <div className="min-w-0 flex-1 basis-72 space-y-2">
          <p className="text-lg font-semibold leading-snug">{takeLine(r)}</p>
          <p className="leading-relaxed text-neutral-300">{f ? f.summary : 'This score covers how you said it. Ask your coach to judge what you said.'}</p>
          {f?.source && <p className="text-sm text-neutral-400">Coached by {f.source}</p>}
        </div>
        <dl className="flex gap-6">
          {(['delivery', 'content'] as const).map(k => (
            <div key={k}>
              <dt className="text-sm capitalize text-neutral-400">{k}</dt>
              <dd className="text-3xl font-extrabold tabular-nums">{r.scores?.[k] == null ? '–' : Math.round(r.scores[k]!)}</dd>
            </div>
          ))}
        </dl>
      </section>

      {f ? <Coaching r={r} f={f} onPlay={canPlay ? play : undefined} /> : !print && <AskCoach title={r.title} />}

      <div className="grid items-start gap-5 xl:grid-cols-[minmax(0,1fr)_340px]">
        <div className="min-w-0 space-y-5">
          <section className="card" aria-labelledby="transcript-title">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <h2 id="transcript-title">Transcript</h2>
              <p className="text-xs text-neutral-400">
                <span className="rounded bg-amber-500/20 px-1 text-amber-200">fillers</span> and{' '}
                <span className="underline decoration-sky-400 decoration-dotted decoration-2 underline-offset-4">words to swap</span>
                {canPlay && '. Click a word to hear it.'}
              </p>
            </div>
            <Transcript r={r} playhead={playhead} onPlay={canPlay ? play : undefined} />
            {canPlay && (
              <audio
                ref={audio}
                controls
                src={rehearsalsApi.audioUrl(r.id)}
                className="no-print sticky bottom-3 mt-4 w-full"
                aria-label="Your recording"
                onTimeUpdate={e => setPlayhead(e.currentTarget.currentTime)}
              />
            )}
          </section>

          <section className="card keep-together">
            <h2>From start to finish</h2>
            <p className="hint mb-3">The shaded band is the target. Ticks at the bottom are fillers.</p>
            <TimelineChart
              panels={panels}
              duration={r.duration_sec ?? a.duration}
              boundaries={r.segments.slice(1).map(s => ({ t: s.start, label: `Slide ${s.slide_idx + 1}` }))}
              marks={a.fillers.items.map(x => ({ t: x.start, label: `“${x.filler}”` }))}
              cursor={playhead}
              onSeek={canPlay ? play : undefined}
            />
          </section>

          {r.deck_id && <Slides r={r} slides={deck.data?.slides ?? []} onPlay={canPlay ? play : undefined} />}
        </div>

        <div className="space-y-5">
          <section className="card keep-together">
            <h2 className="mb-4">Delivery scores</h2>
            <ScoreBars items={scores} />
          </section>
          {cues.length > 0 && (
            <section className="card" data-testid="notes">
              <h2 className="mb-3">Coaching notes</h2>
              <ul className="space-y-3 text-sm">
                {cues.map(c => <Note key={c.id} cue={c} onPlay={canPlay ? play : undefined} />)}
              </ul>
            </section>
          )}
          {a.language.items.length > 0 && (
            <section className="card keep-together">
              <h2 className="mb-3">Words to swap</h2>
              <dl className="space-y-3 text-sm">
                {a.language.items.slice(0, 12).map((it, i) => (
                  <div key={i}>
                    <dt className="font-semibold">
                      “{it.text}” <span className="font-normal text-neutral-400">at {clock(it.t)}</span>
                    </dt>
                    <dd className="text-neutral-300">{it.tip}</dd>
                  </div>
                ))}
              </dl>
            </section>
          )}
        </div>
      </div>

      {!print && (
        <footer className="flex flex-wrap justify-end gap-2">
          {r.has_audio && (
            <button
              className="btn btn-quiet"
              onClick={async () => {
                if (!window.confirm('Delete the recording? The report and transcript stay.')) return;
                try {
                  await rehearsalsApi.deleteAudio(r.id);
                  await qc.invalidateQueries({ queryKey: ['rehearsal', r.id] });
                  toast('Recording deleted.');
                } catch (e) {
                  toast(errorText(e), 'error');
                }
              }}
            >
              Delete the recording only
            </button>
          )}
          <DeleteTake id={r.id} />
        </footer>
      )}
    </article>
  );
}

function Note({ cue, onPlay }: { cue: Cue; onPlay?: (t: number) => void }) {
  const { icon: Icon, tone } = CUE[cue.severity];
  return (
    <li className="flex gap-2.5">
      <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${tone}`} aria-hidden />
      <span>
        {cue.message}{' '}
        {cue.t != null && onPlay && (
          <button className="link whitespace-nowrap" onClick={() => onPlay(cue.t!)}>
            Hear it at {clock(cue.t)}
          </button>
        )}
      </span>
    </li>
  );
}

function AskCoach({ title }: { title: string }) {
  return (
    <section className="card no-print space-y-4 border-purple-500/40" data-testid="ask-coach">
      <div>
        <h2 className="flex items-center gap-2">
          <Sparkles className="h-5 w-5 text-purple-300" aria-hidden /> Get coached on this take
        </h2>
        <p className="hint mt-1">
          Say one of these in Claude, ChatGPT or Gemini, typed or by voice. The advice is saved here by itself.{' '}
          <Link to="/settings/apps" className="link">Connect an app</Link>
        </p>
      </div>
      <div className="grid gap-3 lg:grid-cols-2">
        <CopyText label="ask for coaching" text={`Coach me on my take “${title}” in Pitch Coach.`} />
        <CopyText label="ask for investor questions" text={`Use Pitch Coach to play an investor who just heard “${title}”.`} />
      </div>
    </section>
  );
}

function Coaching({ r, f, onPlay }: { r: Rehearsal; f: Feedback; onPlay?: (t: number) => void }) {
  const missing = Object.entries(f.scorecard.checklist ?? {}).filter(([, there]) => !there).map(([part]) => part);
  return (
    <div className="space-y-5" data-testid="coaching">
      {f.priorities.length > 0 && (
        <section>
          <h2 className="mb-3">Fix these first</h2>
          <ol className="grid gap-4 lg:grid-cols-3">
            {f.priorities.map((p, i) => (
              <li key={i} className="card keep-together space-y-2">
                <h3 className="flex items-start gap-2.5 font-semibold leading-snug">
                  <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-purple-600/25 text-xs font-bold text-purple-300">{i + 1}</span>
                  {p.title}
                </h3>
                <p className="text-sm leading-relaxed text-neutral-300">{p.detail}</p>
                {p.evidence.map((e, k) => {
                  const cue = r.cues.find(c => c.id === e);
                  if (!cue) return <p key={k} className="text-sm text-neutral-400">You said “{e}”</p>;
                  return cue.t == null || !onPlay ? (
                    <p key={k} className="text-sm text-neutral-400">{cue.message}</p>
                  ) : (
                    <button key={k} className="link flex items-center gap-1 text-sm" onClick={() => onPlay(cue.t!)}>
                      <Play className="h-3.5 w-3.5" aria-hidden /> Hear it at {clock(cue.t)}
                    </button>
                  );
                })}
              </li>
            ))}
          </ol>
        </section>
      )}
      <div className="grid gap-5 lg:grid-cols-2">
        <section className="card keep-together">
          <h2>Pitch rubric, out of 10</h2>
          <div className="grid items-center gap-4 sm:grid-cols-[220px_minmax(0,1fr)]">
            <RadarChart title="Pitch rubric, six marks out of 10" data={CRITERIA.map(d => ({ label: d[0].toUpperCase() + d.slice(1), value: Math.round(f.scorecard[d]?.score ?? 0) }))} />
            <ul className="space-y-2 text-sm">
              {CRITERIA.filter(c => f.scorecard[c]?.feedback).map(c => (
                <li key={c}>
                  <span className="font-semibold capitalize">{c}</span> <span className="text-neutral-300">{f.scorecard[c].feedback}</span>
                </li>
              ))}
            </ul>
          </div>
          {missing.length > 0 && <p className="mt-3 text-sm font-medium text-amber-300">Not in your pitch yet: {missing.join(', ')}.</p>}
        </section>
        <div className="space-y-5">
          {f.rewrite && (
            <section className="card keep-together">
              <h2 className="mb-2">Say it like this</h2>
              <p className="text-sm text-neutral-500 line-through">{f.rewrite.original}</p>
              <p className="mt-2 text-lg font-medium leading-relaxed text-purple-200">{f.rewrite.improved}</p>
            </section>
          )}
          {f.strengths.length > 0 && (
            <section className="card keep-together">
              <h2 className="mb-2">Keep doing</h2>
              <ul className="space-y-2 text-sm text-neutral-300">
                {f.strengths.map((s, i) => (
                  <li key={i} className="flex gap-2">
                    <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" aria-hidden /> {s}
                  </li>
                ))}
              </ul>
            </section>
          )}
        </div>
      </div>
    </div>
  );
}

function Slides({ r, slides, onPlay }: { r: Rehearsal; slides: Awaited<ReturnType<typeof decksApi.get>>['slides']; onPlay?: (t: number) => void }) {
  return (
    <section className="card">
      <h2 className="mb-1">Slide by slide</h2>
      <ol className="divide-y divide-white/10">
        {r.segments.map((seg, i) => {
          const slide = slides.find(s => s.idx === seg.slide_idx);
          const first = r.segments.findIndex(s => s.slide_idx === seg.slide_idx) === i;
          const advice = first ? r.feedback?.slide_feedback.find(x => x.slide_idx === seg.slide_idx) : undefined;
          const st = seg.stats;
          const late = st.budget != null && st.duration > st.budget * 1.25;
          return (
            <li key={i} className="keep-together grid gap-4 py-4 last:pb-0 sm:grid-cols-[168px_minmax(0,1fr)]" data-testid="slide-row">
              <div className="hidden sm:block">{slide && <SlideView deckId={r.deck_id!} slide={slide} />}</div>
              <div className="min-w-0 space-y-2">
                <p className="font-semibold">
                  {seg.slide_idx + 1}. {slide?.title || 'Slide'}
                </p>
                <p className="flex flex-wrap gap-1.5">
                  <span className={`chip ${late ? 'bg-rose-500/15 text-rose-300' : ''}`}>
                    {clock(st.duration)}
                    {st.budget ? ` of ${clock(st.budget)}` : ''}
                  </span>
                  <span className="chip">{st.words ? `${Math.round(st.wpm)} words a minute` : 'Nothing said'}</span>
                  {st.fillers > 0 && <span className="chip bg-amber-500/15 text-amber-300">{st.fillers === 1 ? '1 filler' : `${st.fillers} fillers`}</span>}
                </p>
                {advice && <p className="text-sm text-neutral-300">{advice.feedback}</p>}
                {advice?.suggested_line && <p className="text-sm font-medium text-purple-200">Try: “{advice.suggested_line}”</p>}
                {onPlay && (
                  <button className="link flex min-h-[32px] items-center gap-1 text-sm" onClick={() => onPlay(seg.start)}>
                    <Play className="h-3.5 w-3.5" aria-hidden /> Play this slide
                  </button>
                )}
              </div>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
