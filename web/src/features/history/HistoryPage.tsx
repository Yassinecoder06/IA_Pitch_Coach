import React, { useMemo, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { ArrowLeftRight, CheckCircle2, CircleDashed, History, Mic, Plus, Trash2, Trophy, XCircle } from 'lucide-react';
import { PageHeader } from '@/components/PageHeader';
import { TrendChart } from '@/components/ui/charts';
import { decksApi } from '@/lib/decks';
import { clock, day, errorText } from '@/lib/format';
import { spokenLabel } from '@/lib/language';
import { FACT_INFO, rehearsalsApi, SCORE_LABELS, type Goal } from '@/lib/rehearsals';
import { STATUS_TEXT } from '@/lib/take';
import { toast } from '@/stores/toast';

const whole = (v: number | null | undefined) => (v == null ? '–' : Math.round(v));

export function HistoryPage() {
  const navigate = useNavigate();
  const [deckId, setDeckId] = useState('');
  const [picked, setPicked] = useState<string[]>([]);
  const decks = useQuery({ queryKey: ['decks'], queryFn: decksApi.list });
  const list = useQuery({
    queryKey: ['rehearsals', deckId],
    queryFn: () => rehearsalsApi.list(deckId || undefined),
    refetchInterval: q => (q.state.data?.rehearsals.some(r => r.status === 'processing') ? 3000 : false),
  });
  const takes = useMemo(() => list.data?.rehearsals ?? [], [list.data]);
  const done = useMemo(() => takes.filter(r => r.status === 'done').reverse(), [takes]);
  const best = done.reduce<(typeof done)[number] | null>((b, r) => ((r.overall_score ?? -1) > (b?.overall_score ?? -1) ? r : b), null);
  const deckTitle = Object.fromEntries((decks.data?.decks ?? []).map(d => [d.id, d.title]));

  const toggle = (id: string) => setPicked(p => (p.includes(id) ? p.filter(x => x !== id) : [...p, id].slice(-2)));
  // Newest first in the list, so the later one of the pair comes first.
  const [later, earlier] = takes.filter(r => picked.includes(r.id));

  if (list.error) return <p className="p-6" role="alert">{errorText(list.error)}</p>;
  if (!list.data) return <p className="p-6 text-neutral-400" role="status">Loading…</p>;
  if (!takes.length && !deckId) {
    return (
      <div className="flex min-h-full flex-col items-center justify-center gap-4 p-6 text-center">
        <History className="h-12 w-12 text-purple-400" aria-hidden />
        <h1>No takes yet</h1>
        <p className="hint max-w-sm">Every pitch you record lands here, with its score, so you can watch yourself improve.</p>
        <Link to="/rehearse" className="btn btn-primary">
          <Mic className="h-4 w-4" /> Record your first take
        </Link>
      </div>
    );
  }

  return (
    <div className="page">
      <PageHeader title="History" hint="Every take, how you are trending, and whether you reach your goals.">
        <select
          className="field !mt-0 w-full sm:w-60"
          aria-label="Show takes of"
          value={deckId}
          onChange={e => {
            setDeckId(e.target.value);
            setPicked([]);
          }}
        >
          <option value="">All decks</option>
          {(decks.data?.decks ?? []).map(d => (
            <option key={d.id} value={d.id}>
              {d.title}
            </option>
          ))}
        </select>
      </PageHeader>

      <section className="grid items-start gap-5 xl:grid-cols-[minmax(0,1fr)_360px]">
        <div className="card min-w-0" data-testid="trend">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h2>Trend</h2>
            {best && done.length > 1 && (
              <Link to={`/report/${best.id}`} className="flex min-w-0 items-center gap-1.5 text-sm text-amber-300 hover:underline">
                <Trophy className="h-4 w-4 shrink-0" aria-hidden />
                <span className="truncate">
                  Best: {best.title}, {whole(best.overall_score)}
                </span>
              </Link>
            )}
          </div>
          <TrendChart
            labels={done.map(r => new Date(r.created_at).toLocaleDateString(undefined, { month: 'short', day: 'numeric' }))}
            series={[
              { key: 'overall', label: 'Overall', color: 'var(--viz-series-1)', values: done.map(r => r.overall_score) },
              { key: 'delivery', label: 'Delivery', color: 'var(--viz-series-2)', values: done.map(r => r.scores?.delivery ?? null) },
              { key: 'content', label: 'Content', color: 'var(--viz-series-3)', values: done.map(r => r.scores?.content ?? null) },
            ]}
            onSelect={i => navigate(`/report/${done[i].id}`)}
          />
        </div>
        <Goals />
      </section>

      <section className="card !p-0">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/10 p-4 sm:px-5">
          <div>
            <h2>Takes</h2>
            <p className="hint">Tick two to compare them.</p>
          </div>
          <button className="btn btn-primary" disabled={picked.length !== 2} onClick={() => navigate(`/history/compare?a=${earlier.id}&b=${later.id}`)}>
            <ArrowLeftRight className="h-4 w-4" /> Compare {picked.length ? `(${picked.length} of 2)` : ''}
          </button>
        </div>
        <ul className="divide-y divide-white/10" data-testid="takes">
          {takes.map(r => (
            <li key={r.id} className={`flex items-center gap-4 px-4 py-3 sm:px-5 ${picked.includes(r.id) ? 'bg-purple-600/10' : 'hover:bg-white/[0.03]'}`}>
              <input type="checkbox" className="!h-5 !w-5" checked={picked.includes(r.id)} disabled={r.status !== 'done'} onChange={() => toggle(r.id)} aria-label={`Compare ${r.title}`} />
              <Link to={`/report/${r.id}`} className="min-w-0 flex-1">
                <span className="flex items-center gap-2 font-semibold">
                  <span className="truncate">{r.title}</span>
                  {best?.id === r.id && done.length > 1 && <Trophy className="h-4 w-4 shrink-0 text-amber-300" aria-label="Your best take" />}
                </span>
                <span className="block truncate text-sm text-neutral-400">
                  {day(r.created_at)}, {clock(r.duration_sec)} long{r.deck_id ? `, ${deckTitle[r.deck_id] ?? 'deleted deck'}` : ''}
                  {spokenLabel(r.language) === 'Français' && ', in French'}
                </span>
              </Link>
              {r.status === 'done' ? (
                <dl className="flex shrink-0 gap-5 text-right">
                  {([['Delivery', r.scores?.delivery], ['Content', r.scores?.content]] as const).map(([k, v]) => (
                    <div key={k} className="hidden w-14 sm:block">
                      <dt className="text-xs text-neutral-400">{k}</dt>
                      <dd className="font-semibold tabular-nums">{whole(v)}</dd>
                    </div>
                  ))}
                  <div className="w-14">
                    <dt className="text-xs text-neutral-400">Overall</dt>
                    <dd className="text-xl font-extrabold leading-tight tabular-nums">{whole(r.overall_score)}</dd>
                  </div>
                </dl>
              ) : (
                <span className={`chip ${r.status === 'failed' ? 'bg-rose-500/15 text-rose-300' : ''}`}>{STATUS_TEXT[r.status]}</span>
              )}
            </li>
          ))}
          {!takes.length && <li className="p-8 text-center text-neutral-400">No takes with this deck yet.</li>}
        </ul>
      </section>
    </div>
  );
}

const OP_TEXT = { gte: 'at least', lte: 'at most', between: 'between' };
const goalLabel = (metric: string) => FACT_INFO[metric]?.label ?? `${SCORE_LABELS[metric] ?? metric} score`;
const goalUnit = (metric: string) => FACT_INFO[metric]?.unit ?? '';

function Goals() {
  const qc = useQueryClient();
  const { data } = useQuery({ queryKey: ['goals'], queryFn: rehearsalsApi.goals });
  const [open, setOpen] = useState(false);
  const [metric, setMetric] = useState('fillers_per_min');
  const [op, setOp] = useState<Goal['op']>('lte');
  const [target, setTarget] = useState('3');
  const [targetMax, setTargetMax] = useState('160');
  const refresh = () => qc.invalidateQueries({ queryKey: ['goals'] });
  const fail = (e: unknown) => toast(errorText(e), 'error');
  const add = useMutation({
    mutationFn: () => rehearsalsApi.addGoal({ metric, op, target: Number(target), target_max: op === 'between' ? Number(targetMax) : null }),
    onSuccess: () => {
      setOpen(false);
      return refresh();
    },
    onError: fail,
  });
  const remove = useMutation({ mutationFn: rehearsalsApi.deleteGoal, onSuccess: refresh, onError: fail });

  return (
    <div className="card" data-testid="goals">
      <div className="mb-3 flex items-center justify-between">
        <h2>Goals</h2>
        <button className="btn btn-quiet px-3" aria-expanded={open} onClick={() => setOpen(o => !o)}>
          <Plus className={`h-4 w-4 transition-transform ${open ? 'rotate-45' : ''}`} /> {open ? 'Close' : 'Add a goal'}
        </button>
      </div>
      {open && (
        <form
          className="well mb-3 space-y-3"
          onSubmit={e => {
            e.preventDefault();
            add.mutate();
          }}
        >
          <label className="label">
            What to improve
            <select className="field" value={metric} onChange={e => setMetric(e.target.value)}>
              {(data?.metrics ?? []).map(m => (
                <option key={m} value={m}>
                  {goalLabel(m)}
                </option>
              ))}
            </select>
          </label>
          <div className="flex gap-2">
            <label className="label flex-1">
              Target
              <select className="field" value={op} onChange={e => setOp(e.target.value as Goal['op'])}>
                <option value="gte">at least</option>
                <option value="lte">at most</option>
                <option value="between">between</option>
              </select>
            </label>
            <label className="label w-20">
              Number
              <input className="field" type="number" step="any" required value={target} onChange={e => setTarget(e.target.value)} />
            </label>
            {op === 'between' && (
              <label className="label w-20">
                and
                <input className="field" type="number" step="any" required value={targetMax} onChange={e => setTargetMax(e.target.value)} />
              </label>
            )}
          </div>
          <button className="btn btn-primary w-full" disabled={add.isPending}>
            Save goal
          </button>
        </form>
      )}
      <ul className="space-y-2">
        {(data?.goals ?? []).map(g => {
          const Icon = g.status === 'met' ? CheckCircle2 : g.status === 'not_met' ? XCircle : CircleDashed;
          const tone = g.status === 'met' ? 'text-emerald-300' : g.status === 'not_met' ? 'text-rose-300' : 'text-neutral-400';
          return (
            <li key={g.id} className="well flex items-start gap-3">
              <Icon className={`mt-0.5 h-5 w-5 shrink-0 ${tone}`} aria-hidden />
              <div className="min-w-0 flex-1 text-sm">
                <p className="font-semibold">
                  {goalLabel(g.metric)} {OP_TEXT[g.op]} {g.target}
                  {g.op === 'between' ? ` and ${g.target_max}` : ''} {goalUnit(g.metric)}
                </p>
                <p className={tone}>{g.status === 'no_data' ? 'Record a take to check it' : `${g.status === 'met' ? 'Met' : 'Not met yet'}, ${g.latest} in your last take`}</p>
              </div>
              <button className="btn btn-quiet btn-icon -my-1 -mr-1" onClick={() => remove.mutate(g.id)} aria-label={`Remove goal: ${goalLabel(g.metric)}`}>
                <Trash2 className="h-4 w-4" />
              </button>
            </li>
          );
        })}
        {data?.goals.length === 0 && !open && <li className="hint">Pick one number to improve, such as fewer than 3 fillers a minute.</li>}
      </ul>
    </div>
  );
}
