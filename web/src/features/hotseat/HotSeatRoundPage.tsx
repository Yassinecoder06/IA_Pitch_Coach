import { useCallback, useEffect, useRef, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { ChevronRight, Loader2, Mic, Play, RotateCcw, Sparkles, Square } from 'lucide-react';
import { CopyText } from '@/components/CopyText';
import { PageHeader } from '@/components/PageHeader';
import { Sending, useLeaveWarning } from '@/components/Sending';
import { useTake } from '@/features/rehearse/useTake';
import { count, dayAndTime, errorText } from '@/lib/format';
import { hotSeatApi, SECONDS, type AnswerReview, type HotSeat, type Round } from '@/lib/hotSeat';
import { rehearsalsApi } from '@/lib/rehearsals';
import { toast } from '@/stores/toast';
import { NumberField, within } from './NumberField';

/** Time to finish a sentence before the next question comes. */
const GRACE = 3;

const VERDICT: Record<AnswerReview['verdict'], [label: string, tone: string]> = {
  answered: ['Answered', 'bg-emerald-500/15 text-emerald-300'],
  partly: ['Partly answered', 'bg-amber-500/15 text-amber-300'],
  dodged: ['Not answered', 'bg-rose-500/15 text-rose-300'],
};

export function HotSeatRoundPage() {
  const { seatId = '' } = useParams();
  const { data: seat, error } = useQuery({
    queryKey: ['hot-seat', seatId],
    queryFn: () => hotSeatApi.get(seatId),
    // Quickly while the answers are transcribed, then slowly until the coach has saved a review.
    refetchInterval: q => {
      const latest = q.state.data?.rounds[0];
      return latest?.status === 'processing' ? 1500 : latest?.status === 'done' && !latest.review ? 8000 : false;
    },
  });
  if (error) return <p className="p-6" role="alert">{errorText(error)}</p>;
  if (!seat) return <p className="p-6 text-neutral-400" role="status">Loading…</p>;
  return <Seat key={seat.id} seat={seat} />;
}

function Seat({ seat }: { seat: HotSeat }) {
  const qc = useQueryClient();
  const navigate = useNavigate();
  const take = useTake();
  const [again, setAgain] = useState(false);
  const [asked, setAsked] = useState(String(seat.questions.length));
  const [seconds, setSeconds] = useState(String(seat.seconds));
  const [finished, setFinished] = useState<{ audio: Blob; info: Parameters<typeof hotSeatApi.answer>[2] } | null>(null);
  const [sendError, setSendError] = useState<string | null>(null);
  const live = take.phase === 'live';
  useLeaveWarning(live || !!finished);

  const send = async (f: NonNullable<typeof finished>) => {
    setSendError(null);
    try {
      await hotSeatApi.answer(seat.id, f.audio, f.info);
      await qc.invalidateQueries({ queryKey: ['hot-seat', seat.id] });
      setAgain(false);
      setFinished(null);
    } catch (e) {
      setSendError(errorText(e));
    }
  };

  const finish = async () => {
    const result = await take.stop();
    if (!result?.audio) return toast('Nothing was recorded. Check your microphone and start again.', 'error');
    const f = { audio: result.audio, info: { seconds: Number(seconds), events: result.slide_events } };
    setFinished(f);
    void send(f);
  };

  if (live) return <Asking questions={seat.questions.slice(0, Number(asked))} seconds={Number(seconds)} take={take} onFinish={finish} />;
  if (finished) return <Sending audio={finished.audio} title={`Hot seat, ${seat.title}`} error={sendError} onRetry={() => void send(finished)} />;

  const start = again || !seat.rounds.length;
  const limits = { min: 1, max: seat.questions.length };
  return (
    <div className="page">
      <PageHeader title={seat.title} hint={`${count(seat.questions.length, 'investor question')} from ${seat.source}, ${dayAndTime(seat.created_at)}`} back={{ to: '/hot-seat', label: 'Hot seat' }}>
        {!start && (
          <button className="btn btn-primary" onClick={() => setAgain(true)}>
            <RotateCcw className="h-4 w-4" /> Answer again
          </button>
        )}
      </PageHeader>
      {start ? (
        <form
          className="card mx-auto max-w-xl space-y-5"
          onSubmit={e => {
            e.preventDefault();
            void take.start(true);
          }}
        >
          <div>
            <h2>Ready when you are</h2>
            <p className="hint mt-1">Each question appears once and the clock starts with it. Answer out loud. The first sentence should be the answer.</p>
          </div>
          <div className="grid grid-cols-2 gap-5">
            <NumberField label="Questions" value={asked} {...limits} onChange={setAsked} />
            <NumberField label="Seconds per answer" value={seconds} {...SECONDS} onChange={setSeconds} />
          </div>
          {take.error && <p role="alert" className="text-sm font-medium text-rose-300">{take.error}</p>}
          <button className="btn btn-primary min-h-[52px] w-full text-base" disabled={take.phase === 'starting' || !within(asked, limits) || !within(seconds, SECONDS)}>
            <Mic className="h-5 w-5" /> {take.phase === 'starting' ? 'Allow the microphone…' : 'Ask me the first question'}
          </button>
          {again && <button type="button" className="btn btn-quiet w-full" onClick={() => setAgain(false)}>Back to my answers</button>}
        </form>
      ) : (
        <Results seat={seat} />
      )}
      <footer className="flex justify-end">
        <button
          className="btn btn-danger"
          onClick={async () => {
            if (!window.confirm('Delete this hot seat, your answers and their recordings? This cannot be undone.')) return;
            try {
              await hotSeatApi.remove(seat.id);
              await qc.invalidateQueries({ queryKey: ['hot-seats'] });
              navigate('/hot-seat');
            } catch (e) {
              toast(errorText(e), 'error');
            }
          }}
        >
          Delete this hot seat
        </button>
      </footer>
    </div>
  );
}

function Asking({ questions, seconds, take, onFinish }: { questions: string[]; seconds: number; take: ReturnType<typeof useTake>; onFinish: () => void }) {
  const [index, setIndex] = useState(0);
  const [shownAt, setShownAt] = useState(0);
  const [elapsed, setElapsed] = useState(0);
  const stopping = useRef(false);
  const { session, slide } = take;
  const last = index === questions.length - 1;

  useEffect(() => {
    const t = setInterval(() => setElapsed(session.current?.elapsed ?? 0), 200);
    return () => clearInterval(t);
  }, [session]);

  const next = useCallback(() => {
    if (last) {
      if (stopping.current) return;
      stopping.current = true;
      return onFinish();
    }
    setIndex(index + 1);
    setShownAt(session.current?.elapsed ?? 0);
    slide(index + 1);
  }, [last, index, onFinish, session, slide]);

  const used = Math.max(0, elapsed - shownAt);
  const over = used >= seconds + GRACE;
  useEffect(() => {
    if (over) next();
  }, [over]); // eslint-disable-line react-hooks/exhaustive-deps

  const left = Math.max(0, Math.ceil(seconds - used));
  const late = left === 0;
  const tone = late ? 'text-rose-300' : left <= 10 ? 'text-amber-300' : 'text-white';
  // Covers the sidebar too: one stray click there would lose the answers.
  return (
    <div className="fixed inset-0 z-40 flex flex-col overflow-y-auto bg-app" data-testid="hot-seat-live">
      <header className="flex items-center gap-4 border-b border-white/10 bg-neutral-950 px-4 py-3 sm:px-6">
        <span className="chip bg-rose-500/15 text-rose-300">
          <span className="h-2 w-2 animate-pulse rounded-full bg-rose-500" aria-hidden /> Recording
        </span>
        <p className="text-sm font-semibold" data-testid="question-counter">Question {index + 1} of {questions.length}</p>
        {!last && (
          <button className="btn btn-quiet ml-auto" onClick={() => { if (!stopping.current) { stopping.current = true; onFinish(); } }}>
            <Square className="h-4 w-4" /> Stop here
          </button>
        )}
      </header>
      <div className="mx-auto flex w-full max-w-4xl flex-1 flex-col items-center justify-center gap-8 p-6 text-center">
        <p className="text-balance text-2xl font-bold leading-snug sm:text-4xl" aria-live="polite" data-testid="question">{questions[index]}</p>
        <p className={`text-7xl font-extrabold tabular-nums ${tone}`} role="timer" data-testid="time-left">{left}</p>
        <div className="h-2 w-full max-w-md overflow-hidden rounded-full bg-white/10" aria-hidden>
          <div className={`h-full rounded-full ${late ? 'bg-rose-500' : left <= 10 ? 'bg-amber-500' : 'bg-purple-500'}`} style={{ width: `${Math.max(0, 100 - (used / seconds) * 100)}%` }} />
        </div>
        <p className="min-h-[24px] text-neutral-400">{late ? 'Time is up. Finish your sentence.' : ''}</p>
        <button className="btn btn-primary min-h-[52px] px-8 text-base" onClick={next}>
          {last ? 'Finish' : 'Next question'} <ChevronRight className="h-5 w-5" />
        </button>
      </div>
    </div>
  );
}

function Results({ seat }: { seat: HotSeat }) {
  const qc = useQueryClient();
  const audio = useRef<HTMLAudioElement | null>(null);
  const [shown, setShown] = useState(0);
  const round: Round = seat.rounds[shown] ?? seat.rounds[0];

  const play = (t: number) => {
    if (!audio.current) return;
    audio.current.currentTime = t;
    void audio.current.play().catch(() => undefined);
  };

  return (
    <div className="space-y-5">
      {seat.rounds.length > 1 && (
        <label className="label max-w-xs">
          Round
          <select className="field" value={shown} onChange={e => setShown(Number(e.target.value))}>
            {seat.rounds.map((r, i) => (
              <option key={r.id} value={i}>
                Round {seat.rounds.length - i}, {dayAndTime(r.created_at)}
              </option>
            ))}
          </select>
        </label>
      )}
      {round.status === 'processing' && (
        <p className="card flex items-center gap-3" role="status">
          <Loader2 className="h-5 w-5 animate-spin text-purple-400" aria-hidden /> Writing down your answers. It takes a few seconds.
        </p>
      )}
      {round.status === 'failed' && (
        <div className="card flex flex-wrap items-center justify-between gap-3" role="alert">
          <p>{round.error}</p>
          {round.has_audio && (
            <button
              className="btn"
              onClick={async () => {
                try {
                  await rehearsalsApi.retry(round.id);
                  await qc.invalidateQueries({ queryKey: ['hot-seat', seat.id] });
                } catch (e) {
                  toast(errorText(e), 'error');
                }
              }}
            >
              Try again
            </button>
          )}
        </div>
      )}
      {round.status === 'done' && (
        <>
          {round.review ? (
            <section className="card border-purple-500/40" data-testid="hot-seat-review">
              <p className="mb-1.5 flex items-center gap-1.5 text-xs font-medium text-purple-300">
                <Sparkles className="h-3.5 w-3.5" aria-hidden /> {round.review.source}
              </p>
              <p className="leading-relaxed">{round.review.summary}</p>
            </section>
          ) : shown === 0 && (
            <section className="card space-y-3 border-purple-500/40" data-testid="ask-judge">
              <div>
                <h2>Did you really answer?</h2>
                <p className="hint mt-0.5">Say this to your coach. The verdict and stronger answers show up here by themselves.</p>
              </div>
              <CopyText label="ask for a verdict" text={`Judge my hot seat answers in Pitch Coach (hot seat ${seat.id}) and save the review.`} />
            </section>
          )}
          {round.has_audio && <audio ref={audio} controls preload="metadata" className="w-full" src={rehearsalsApi.audioUrl(round.id)} />}
          <ol className="space-y-4">
            {round.answers.map(a => {
              const review = round.review?.answers.find(x => x.question_number === a.question_number);
              return (
                <li key={a.question_number} className="card space-y-3" data-testid="answer">
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <h2 className="min-w-0 flex-1 basis-64">{a.question_number}. {seat.questions[a.question_number - 1]}</h2>
                    {review && <span className={`chip ${VERDICT[review.verdict][1]}`}>{VERDICT[review.verdict][0]}</span>}
                  </div>
                  <p className={a.said ? 'leading-relaxed text-neutral-300' : 'text-neutral-400'}>{a.said || 'You said nothing.'}</p>
                  {a.said && (
                    <p className="flex flex-wrap items-center gap-1.5">
                      <span className={`chip ${a.started_after! > 5 ? 'bg-amber-500/15 text-amber-300' : ''}`}>Started after {a.started_after!.toFixed(1)} s</span>
                      <span className="chip">{Math.round(a.seconds)} s long</span>
                      <span className="chip">{Math.round(a.wpm!)} words a minute</span>
                      <span className={`chip ${a.fillers ? 'bg-amber-500/15 text-amber-300' : ''}`}>{count(a.fillers, 'filler')}</span>
                      {round.has_audio && (
                        <button className="link flex min-h-[32px] items-center gap-1 px-2 text-sm" onClick={() => play(a.start)}>
                          <Play className="h-3.5 w-3.5" aria-hidden /> Play
                        </button>
                      )}
                    </p>
                  )}
                  {review && <p className="text-sm">{review.feedback}</p>}
                  {review?.better_answer && (
                    <div className="well">
                      <p className="text-xs font-medium text-purple-300">Say it like this</p>
                      <p className="mt-1 font-medium leading-relaxed">{review.better_answer}</p>
                    </div>
                  )}
                </li>
              );
            })}
          </ol>
        </>
      )}
      {round.status === 'failed' && !round.has_audio && <Link to="/hot-seat" className="link">Back to your hot seats</Link>}
    </div>
  );
}
