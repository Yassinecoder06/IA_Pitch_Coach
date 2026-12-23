import { useEffect, useRef, useState } from 'react';
import { Link, useNavigate, useSearchParams } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { ChevronRight, Flame, Loader2, Mic, Plug } from 'lucide-react';
import { CopyText } from '@/components/CopyText';
import { PageHeader } from '@/components/PageHeader';
import { api } from '@/lib/api';
import { count, dayAndTime, errorText } from '@/lib/format';
import { hotSeatApi, QUESTIONS, SECONDS, type HotSeatSummary } from '@/lib/hotSeat';
import { rehearsalsApi } from '@/lib/rehearsals';
import { NumberField, within } from './NumberField';

/** Choose the take, how many questions and how long; the coach writes the questions. */
export function HotSeatPage() {
  const seats = useQuery({ queryKey: ['hot-seats'], queryFn: hotSeatApi.list, refetchInterval: 4000 });
  const takes = useQuery({ queryKey: ['rehearsals', ''], queryFn: () => rehearsalsApi.list() });
  const apps = useQuery({ queryKey: ['connections'], queryFn: api.connections });
  const error = seats.error ?? takes.error ?? apps.error;
  const done = takes.data?.rehearsals.filter(t => t.status === 'done');
  const list = seats.data?.hot_seats;

  return (
    <div className="page">
      <PageHeader title="Investor hot seat" hint="Tough questions about your pitch, answered out loud against the clock." />
      {error ? (
        <p role="alert">{errorText(error)}</p>
      ) : !list || !done || !apps.data ? (
        <p className="text-neutral-400" role="status">Loading…</p>
      ) : (
        <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)]">
          {!done.length ? (
            <Missing title="Record a pitch first" text="The questions are about what you said in it. One rough minute is enough." to="/rehearse" action="Start rehearsing" icon={Mic} />
          ) : !apps.data.apps.length ? (
            <Missing title="Connect a coach first" text="Claude, ChatGPT or Gemini reads your pitch and writes the questions." to="/settings/apps" action="Connect an app" icon={Plug} />
          ) : (
            <Setup takes={done} seats={list} />
          )}
          <section className="card">
            <h2 className="mb-3">Your hot seats</h2>
            {!list.length && <p className="hint">None yet. The questions you ask for show up here.</p>}
            <ul className="-mx-2 space-y-1" data-testid="hot-seats">
              {list.map(s => (
                <li key={s.id}>
                  <Link to={`/hot-seat/${s.id}`} className="flex items-center gap-3 rounded-xl px-2 py-2.5 hover:bg-white/5">
                    <span className="min-w-0 flex-1">
                      <span className="block truncate text-sm font-semibold">{s.title}</span>
                      <span className="block text-xs text-neutral-400">{dayAndTime(s.created_at)}, {count(s.questions, 'question')}, {s.seconds} s each</span>
                    </span>
                    <span className={`chip ${s.rounds ? '' : 'bg-purple-600/25 text-purple-200'}`}>{s.rounds ? count(s.rounds, 'round') : 'Ready to answer'}</span>
                    <ChevronRight className="h-4 w-4 shrink-0 text-neutral-500" aria-hidden />
                  </Link>
                </li>
              ))}
            </ul>
          </section>
        </div>
      )}
    </div>
  );
}

function Setup({ takes, seats }: { takes: { id: string; title: string; created_at: string }[]; seats: HotSeatSummary[] }) {
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const [take, setTake] = useState(() => (takes.find(t => t.id === params.get('take')) ?? takes[0]).id);
  // Starts from the last choice.
  const [questions, setQuestions] = useState(String(seats[0]?.questions ?? 5));
  const [seconds, setSeconds] = useState(String(seats[0]?.seconds ?? 45));
  const known = useRef(new Set(seats.map(s => s.id)));

  // The coach saves the questions from its own app; they open here as soon as they arrive.
  useEffect(() => {
    const fresh = seats.find(s => !known.current.has(s.id));
    if (fresh) navigate(`/hot-seat/${fresh.id}`);
  }, [seats, navigate]);

  const title = takes.find(t => t.id === take)!.title;
  const valid = within(questions, QUESTIONS) && within(seconds, SECONDS);
  return (
    <section className="card space-y-5">
      <label className="label">
        Pitch
        <select className="field" value={take} onChange={e => setTake(e.target.value)}>
          {takes.map(t => (
            <option key={t.id} value={t.id}>
              {t.title} ({dayAndTime(t.created_at)})
            </option>
          ))}
        </select>
      </label>
      <div className="grid grid-cols-2 gap-5">
        <NumberField label="Questions" value={questions} {...QUESTIONS} onChange={setQuestions} />
        <NumberField label="Seconds per answer" value={seconds} {...SECONDS} onChange={setSeconds} />
      </div>
      {valid ? (
        <div className="space-y-2">
          <p className="label">Say this in Claude, ChatGPT or Gemini</p>
          <CopyText label="ask for a hot seat" text={`Prepare an investor hot seat in Pitch Coach for my take “${title}” (id ${take}): ${count(Number(questions), 'question')}, ${seconds} seconds each.`} />
          <p className="hint flex items-center gap-2" role="status">
            <Loader2 className="h-4 w-4 shrink-0 animate-spin text-purple-400" aria-hidden /> Leave this page open. It opens the questions when they are ready.
          </p>
        </div>
      ) : (
        <p role="alert" className="text-sm font-medium text-rose-300">
          Choose {QUESTIONS.min} to {QUESTIONS.max} questions and {SECONDS.min} to {SECONDS.max} seconds.
        </p>
      )}
    </section>
  );
}

function Missing({ title, text, to, action, icon: Icon }: { title: string; text: string; to: string; action: string; icon: typeof Mic }) {
  return (
    <section className="card flex min-h-[260px] flex-col items-center justify-center gap-3 text-center">
      <Flame className="h-10 w-10 text-purple-400" aria-hidden />
      <h2>{title}</h2>
      <p className="hint max-w-sm">{text}</p>
      <Link to={to} className="btn btn-primary">
        <Icon className="h-4 w-4" /> {action}
      </Link>
    </section>
  );
}
