import React, { useCallback, useEffect, useState } from 'react';
import { Link, useNavigate, useSearchParams } from 'react-router-dom';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { ChevronLeft, ChevronRight, Mic, Presentation, Square, StickyNote } from 'lucide-react';
import { PageHeader } from '@/components/PageHeader';
import { Sending, useLeaveWarning } from '@/components/Sending';
import { LanguagePicker } from '@/components/ui/LanguagePicker';
import { SlideView } from '@/features/decks/SlideView';
import { decksApi, type Deck } from '@/lib/decks';
import { clock, count, day, errorText } from '@/lib/format';
import { rehearsalsApi, type TakeInfo } from '@/lib/rehearsals';
import { useAuth } from '@/stores/auth';
import { useSensors } from '@/stores/sensors';
import { toast } from '@/stores/toast';
import { Hud } from './components/Hud';
import { useTake } from './useTake';

interface Finished {
  audio: Blob;
  info: TakeInfo;
}

export function StudioPage() {
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const qc = useQueryClient();
  const language = useAuth(s => s.account!.language);
  const decks = useQuery({ queryKey: ['decks'], queryFn: decksApi.list });
  const [deckId, setDeckId] = useState(params.get('deck') ?? '');
  const deck = useQuery({ queryKey: ['deck', deckId], queryFn: () => decksApi.get(deckId), enabled: !!deckId });
  const [minutes, setMinutes] = useState('3');
  const [title, setTitle] = useState('');
  const [finished, setFinished] = useState<Finished | null>(null);
  const [sendError, setSendError] = useState<string | null>(null);
  const take = useTake();
  const live = take.phase === 'live';
  const target = Math.min(3600, Math.max(10, Math.round((Number(minutes) || 3) * 60)));

  // Default length: the time planned for the deck's slides.
  useEffect(() => {
    const total = deck.data?.slides.reduce((s, x) => s + (x.time_budget_sec ?? 0), 0) ?? 0;
    if (total > 0) setMinutes(String(Math.max(0.5, Math.round((total / 60) * 2) / 2)));
  }, [deck.data]);

  useLeaveWarning(live || !!finished);

  const send = useCallback(async (f: Finished) => {
    setSendError(null);
    try {
      const { id } = await rehearsalsApi.submit(f.audio, f.info);
      void qc.invalidateQueries({ queryKey: ['rehearsals'] });
      setFinished(null);
      navigate(`/report/${id}`, { replace: true });
    } catch (e) {
      setSendError(errorText(e));
    }
  }, [navigate, qc]);

  const stop = useCallback(async () => {
    const result = await take.stop();
    if (!result?.audio) {
      toast('Nothing was recorded. Check your microphone and start again.', 'error');
      return;
    }
    const f: Finished = {
      audio: result.audio,
      info: {
        title: title.trim() || `${deck.data?.title ?? 'Free talk'}, ${day(new Date().toISOString())}`,
        deck_id: deckId || null,
        target_seconds: target,
        language,
        slide_events: deck.data ? result.slide_events : [{ index: 0, t: 0 }],
      },
    };
    setFinished(f);
    void send(f);
  }, [take, title, deck.data, deckId, target, language, send]);

  const first = deck.data?.slides[0];
  return (
    <>
      {finished ? (
        <Sending audio={finished.audio} title={finished.info.title} error={sendError} onRetry={() => void send(finished)} />
      ) : (
        !live && (
          <form
            className="page"
            onSubmit={e => {
              e.preventDefault();
              void take.start(true);
            }}
          >
            <PageHeader title="Rehearsal Studio" hint="Present as if it were the real thing. You get a full report when you stop." />
            <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.15fr)]">
              <div className="card space-y-5">
                <label className="label">
                  Deck
                  <select className="field" value={deckId} onChange={e => setDeckId(e.target.value)}>
                    <option value="">No deck, free talk</option>
                    {(decks.data?.decks ?? []).map(d => (
                      <option key={d.id} value={d.id}>
                        {d.title} ({count(d.slide_count, 'slide')})
                      </option>
                    ))}
                  </select>
                </label>
                <div className="grid gap-5 sm:grid-cols-2">
                  <label className="label">
                    Target length, in minutes
                    <input className="field" type="number" min={0.5} max={60} step={0.5} required value={minutes} onChange={e => setMinutes(e.target.value)} />
                  </label>
                  <label className="label">
                    Name this take
                    <input className="field" value={title} maxLength={200} onChange={e => setTitle(e.target.value)} placeholder="Demo day, run 3" />
                  </label>
                </div>
                <div>
                  <p className="label mb-1.5">Language of the talk</p>
                  <LanguagePicker />
                </div>
                {take.error && (
                  <p role="alert" className="text-sm font-medium text-rose-300">
                    {take.error}
                  </p>
                )}
                <button className="btn btn-primary min-h-[52px] w-full text-base" disabled={take.phase === 'starting' || (!!deckId && !deck.data)}>
                  <Mic className="h-5 w-5" /> {take.phase === 'starting' ? 'Allow the microphone…' : 'Start rehearsal'}
                </button>
              </div>

              <div className="card space-y-4">
                {first && deck.data ? (
                  <>
                    <SlideView deckId={deck.data.id} slide={first} version={deck.data.updated_at} />
                    <ol className="grid grid-cols-4 gap-2">
                      {deck.data.slides.slice(1, 5).map(s => (
                        <li key={s.idx}>
                          <SlideView deckId={deck.data!.id} slide={s} version={deck.data!.updated_at} />
                        </li>
                      ))}
                    </ol>
                    <p className="hint">
                      Arrow keys or space change slides. Your speaker notes show as a teleprompter. <Link className="link" to={`/decks/${deck.data.id}`}>Edit this deck</Link>
                    </p>
                  </>
                ) : (
                  <div className="flex min-h-[280px] flex-col items-center justify-center gap-3 text-center">
                    <Presentation className="h-10 w-10 text-purple-400" aria-hidden />
                    <h2>{deckId ? 'Opening your deck…' : 'Just talk, or bring your slides'}</h2>
                    <p className="hint max-w-sm">With a deck you also get time, pace and advice for every slide.</p>
                    <Link to="/decks" className="btn">
                      Add a deck
                    </Link>
                  </div>
                )}
              </div>
            </div>
          </form>
        )
      )}
      {live && <Presenter deck={deck.data} target={target} take={take} onStop={stop} />}
    </>
  );
}

function Presenter({ deck, target, take, onStop }: {
  deck?: Deck;
  target: number;
  take: ReturnType<typeof useTake>;
  onStop: () => void;
}) {
  const [index, setIndex] = useState(0);
  const [elapsed, setElapsed] = useState(0);
  const [slideStart, setSlideStart] = useState(0);
  const [stopping, setStopping] = useState(false);
  const [notes, setNotes] = useState(true);
  const slides = deck?.slides ?? [];
  const { slide: markSlide, session } = take;

  useEffect(() => {
    const t = setInterval(() => setElapsed(session.current?.elapsed ?? 0), 250);
    return () => clearInterval(t);
  }, [session]);

  const go = useCallback((next: number) => {
    if (next < 0 || next >= slides.length || next === index) return;
    setIndex(next);
    setSlideStart(session.current?.elapsed ?? 0);
    markSlide(next);
  }, [index, slides.length, session, markSlide]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === ' ' && (e.target as HTMLElement)?.tagName === 'BUTTON') return; // space presses the focused button
      const step = ['ArrowRight', 'PageDown', ' '].includes(e.key) ? 1 : ['ArrowLeft', 'PageUp'].includes(e.key) ? -1 : 0;
      if (!step) return;
      e.preventDefault();
      go(index + step);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [go, index]);

  const slide = slides[index];
  const budget = slide?.time_budget_sec ?? (slides.length ? target / slides.length : null);
  const onSlide = elapsed - slideStart;
  const late = elapsed > target;
  const slideLate = budget != null && onSlide > budget;

  // Covers the sidebar too: one stray click there would lose the take.
  return (
    <div className="fixed inset-0 z-40 flex flex-col overflow-y-auto bg-app">
      <header className="sticky top-0 z-10 flex flex-wrap items-center gap-x-5 gap-y-2 border-b border-white/10 bg-neutral-950 px-4 py-3 sm:px-6">
        <span className="chip bg-rose-500/15 text-rose-300">
          <span className="h-2 w-2 animate-pulse rounded-full bg-rose-500" aria-hidden /> Recording
        </span>
        {slide && (
          <p className="text-sm">
            <span data-testid="slide-counter" className="font-semibold">Slide {index + 1} of {slides.length}</span>
            {budget != null && (
              <span className={`ml-3 tabular-nums ${slideLate ? 'font-bold text-rose-300' : 'text-neutral-400'}`}>
                {clock(onSlide)} of {clock(budget)}
              </span>
            )}
          </p>
        )}
        <div className="hidden h-2 min-w-[120px] flex-1 overflow-hidden rounded-full bg-white/10 sm:block" aria-hidden>
          <div className={`h-full rounded-full ${late ? 'bg-rose-500' : 'bg-purple-500'}`} style={{ width: `${Math.min(100, (elapsed / target) * 100)}%` }} />
        </div>
        <p className={`ml-auto text-xl font-bold tabular-nums ${late ? 'text-rose-300' : ''}`} data-testid="total-timer">
          {clock(elapsed)} <span className="text-sm font-medium text-neutral-400">of {clock(target)}</span>
        </p>
        <button
          onClick={() => {
            setStopping(true);
            onStop();
          }}
          disabled={stopping}
          className="btn btn-stop"
        >
          <Square className="h-4 w-4" /> Stop
        </button>
      </header>

      <div className="grid flex-1 content-start gap-5 p-4 sm:p-6 lg:grid-cols-[minmax(0,1fr)_340px]">
        <section className="min-w-0 space-y-4">
          {slide && deck ? (
            <>
              {/* As big as fits above the notes. */}
              <div className="mx-auto max-w-[max(18rem,calc((100dvh-21rem)*16/9))]">
                <SlideView deckId={deck.id} slide={slide} version={deck.updated_at} />
              </div>
              <div className="grid gap-4 md:grid-cols-[minmax(0,1fr)_220px]">
                <div className="card">
                  <button className="flex items-center gap-1.5 text-sm font-medium text-neutral-400 hover:text-white" aria-pressed={notes} onClick={() => setNotes(n => !n)}>
                    <StickyNote className="h-4 w-4" aria-hidden /> {notes ? 'Hide' : 'Show'} teleprompter
                  </button>
                  {notes && <p className="mt-2 whitespace-pre-wrap text-xl leading-relaxed">{slide.notes || 'No notes for this slide.'}</p>}
                </div>
                <div className="flex gap-2 md:flex-col">
                  <div className="hidden md:block">
                    {slides[index + 1] ? <SlideView deckId={deck.id} slide={slides[index + 1]} version={deck.updated_at} /> : <p className="card text-center text-sm text-neutral-400">This is the last slide</p>}
                  </div>
                  <button className="btn btn-icon min-h-[52px] md:hidden" onClick={() => go(index - 1)} disabled={index === 0} aria-label="Previous slide">
                    <ChevronLeft className="h-5 w-5" />
                  </button>
                  <button className="btn btn-primary min-h-[52px] flex-1 md:min-h-[44px] md:flex-none" onClick={() => go(index + 1)} disabled={index >= slides.length - 1}>
                    Next slide <ChevronRight className="h-5 w-5" />
                  </button>
                </div>
              </div>
            </>
          ) : (
            <div className="flex min-h-[220px] flex-col items-center justify-center gap-5 text-center lg:min-h-[60vh]">
              <Level />
              <p className="text-2xl font-bold sm:text-3xl">Talk to one person, not to the room.</p>
            </div>
          )}
        </section>

        <aside className="space-y-4">
          <Hud compact />
        </aside>
      </div>
    </div>
  );
}

/** Your voice, so you can see the microphone hears you. */
function Level() {
  const level = useSensors(s => Math.min(1, Math.max(0, ((s.voice?.levelDb ?? -60) + 55) / 40)));
  return (
    <div className="flex h-24 items-center gap-2" aria-hidden>
      {[0.45, 0.75, 1, 0.6, 0.9, 0.5, 0.35].map((k, i) => (
        <span key={i} className="w-2.5 rounded-full bg-purple-500 transition-[height] duration-100" style={{ height: `${10 + level * k * 86}px` }} />
      ))}
    </div>
  );
}
