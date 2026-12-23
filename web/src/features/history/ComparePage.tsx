import React, { useEffect, useMemo } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { ArrowDownRight, ArrowUpRight, CheckCircle2, CirclePlus, Repeat } from 'lucide-react';
import { PageHeader } from '@/components/PageHeader';
import { day, errorText } from '@/lib/format';
import { FACT_INFO, rehearsalsApi, SCORE_LABELS } from '@/lib/rehearsals';

const GROUPS = [
  { status: 'resolved', title: 'Fixed', icon: CheckCircle2, tone: 'text-emerald-300', empty: 'Nothing fixed yet.' },
  { status: 'persisting', title: 'Still there', icon: Repeat, tone: 'text-amber-300', empty: 'Nothing carried over.' },
  { status: 'new', title: 'New', icon: CirclePlus, tone: 'text-rose-300', empty: 'No new problems.' },
] as const;

/** Direction and judgement never depend on colour alone. */
function Change({ delta, better = 'up' }: { delta: number | null; better?: 'up' | 'down' | null }) {
  if (delta == null) return <span className="text-neutral-500">–</span>;
  if (delta === 0) return <span className="text-neutral-400">same</span>;
  const good = better && delta > 0 === (better === 'up');
  const Icon = delta > 0 ? ArrowUpRight : ArrowDownRight;
  return (
    <span className={`inline-flex items-center gap-0.5 font-semibold ${!better ? 'text-neutral-300' : good ? 'text-emerald-300' : 'text-rose-300'}`}>
      <Icon className="h-4 w-4" aria-hidden />
      {Math.abs(delta)}
      <span className="sr-only">{delta > 0 ? ' higher' : ' lower'}{!better ? '' : good ? ', better' : ', worse'}</span>
    </span>
  );
}

export function ComparePage() {
  const [params, setParams] = useSearchParams();
  const list = useQuery({ queryKey: ['rehearsals', ''], queryFn: () => rehearsalsApi.list() });
  const done = useMemo(() => (list.data?.rehearsals ?? []).filter(r => r.status === 'done'), [list.data]);
  const a = params.get('a') ?? '';
  const b = params.get('b') ?? '';

  // A report only knows itself: compare it with the take before, of the same deck when there is one.
  useEffect(() => {
    const current = done.find(r => r.id === b);
    if (a || !current) return;
    const older = done.filter(r => r.id !== b && r.created_at < current.created_at);
    const pick = older.find(r => r.deck_id === current.deck_id) ?? older[0] ?? done.find(r => r.id !== b);
    if (pick) setParams({ a: pick.id, b }, { replace: true });
  }, [a, b, done, setParams]);

  const cmp = useQuery({ queryKey: ['compare', a, b], queryFn: () => rehearsalsApi.compare(a, b), enabled: !!a && !!b && a !== b });
  const picker = (key: 'a' | 'b', label: string, value: string) => (
    <label className="label min-w-0 flex-1 basis-60">
      {label}
      <select className="field" value={value} onChange={e => setParams({ a, b, [key]: e.target.value })}>
        <option value="">Choose a take</option>
        {done.map(r => (
          <option key={r.id} value={r.id}>
            {r.title} ({day(r.created_at)})
          </option>
        ))}
      </select>
    </label>
  );
  const cell = 'py-2 text-right tabular-nums';

  return (
    <div className="page">
      <PageHeader title="Compare takes" hint="What you fixed, what is still there, and how the numbers moved." back={{ to: '/history', label: 'History' }} />
      {list.data && done.length < 2 && <p className="card">You need two finished takes to compare. <Link to="/rehearse" className="link">Record another one</Link></p>}
      <div className="card flex flex-wrap gap-4">
        {picker('a', 'Then', a)}
        {picker('b', 'Now', b)}
      </div>
      {a && a === b && <p role="alert" className="text-rose-300">Those are the same take. Pick another one.</p>}
      {cmp.error && <p role="alert" className="text-rose-300">{errorText(cmp.error)}</p>}
      {cmp.data && (
        <>
          <section className="grid gap-5 md:grid-cols-3" data-testid="compare-notes">
            {GROUPS.map(g => {
              const items = cmp.data.cues.filter(c => c.status === g.status);
              return (
                <div key={g.status} className="card">
                  <h2 className={`mb-3 flex items-center gap-2 ${g.tone}`}>
                    <g.icon className="h-5 w-5" aria-hidden /> {g.title}
                    {items.length > 0 && `: ${items.length}`}
                  </h2>
                  <ul className="space-y-2 text-sm">
                    {items.map(c => (
                      <li key={c.id} className={g.status === 'resolved' ? 'text-neutral-400 line-through' : ''}>
                        {c.message}
                      </li>
                    ))}
                    {!items.length && <li className="text-neutral-400">{g.empty}</li>}
                  </ul>
                </div>
              );
            })}
          </section>

          <section className="grid items-start gap-5 lg:grid-cols-2">
            {[
              { title: 'Scores out of 100', rows: cmp.data.scores.map(s => ({ ...s, label: SCORE_LABELS[s.metric] ?? s.metric, unit: '', better: 'up' as const, round: true })) },
              { title: 'Measurements', rows: cmp.data.facts.filter(f => f.a != null || f.b != null).map(f => ({ ...f, label: FACT_INFO[f.metric]?.label ?? f.metric, unit: FACT_INFO[f.metric]?.unit ?? '', better: FACT_INFO[f.metric]?.better ?? null, round: false })) },
            ].map(t => (
              <div key={t.title} className="card">
                <table className="w-full text-sm">
                  <caption className="mb-2 text-left text-base font-semibold">{t.title}</caption>
                  <thead>
                    <tr className="text-neutral-400">
                      <th className="text-left font-medium">Measure</th>
                      <th className="text-right font-medium">Then</th>
                      <th className="text-right font-medium">Now</th>
                      <th className="text-right font-medium">Change</th>
                    </tr>
                  </thead>
                  <tbody>
                    {t.rows.map(row => (
                      <tr key={row.metric} className="border-t border-white/10">
                        <th scope="row" className="py-2 text-left font-medium">
                          {row.label} {row.unit && <span className="text-sm text-neutral-400">{row.unit}</span>}
                        </th>
                        {[row.a, row.b].map((v, i) => (
                          <td key={i} className={cell}>
                            {v == null ? '–' : row.round ? Math.round(v) : v}
                          </td>
                        ))}
                        <td className={cell}>
                          <Change delta={row.delta != null && row.round ? Math.round(row.delta) : row.delta} better={row.better} />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ))}
          </section>

          {(cmp.data.priorities.a.length > 0 || cmp.data.priorities.b.length > 0) && (
            <section className="grid gap-5 md:grid-cols-2">
              {(['a', 'b'] as const).map(k => (
                <div key={k} className="card">
                  <h2 className="mb-2">{k === 'a' ? 'What you were told then' : 'What you are told now'}</h2>
                  <ol className="list-decimal space-y-1 pl-5 text-sm">
                    {cmp.data.priorities[k].map((p, i) => (
                      <li key={i}>{p}</li>
                    ))}
                  </ol>
                  {!cmp.data.priorities[k].length && <p className="hint">Not coached yet.</p>}
                  <Link to={`/report/${cmp.data[k].id}`} className="link mt-3 inline-block text-sm">
                    Read {cmp.data[k].title}
                  </Link>
                </div>
              ))}
            </section>
          )}
        </>
      )}
    </div>
  );
}
