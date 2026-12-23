import { useEffect, useMemo, useRef, useState } from 'react';

/** The chart is drawn at its real width, so its text stays readable on a phone. */
function useWidth() {
  const ref = useRef<HTMLDivElement | null>(null);
  const [width, setWidth] = useState(720);
  useEffect(() => {
    if (!ref.current) return;
    const seen = new ResizeObserver(([entry]) => setWidth(Math.max(280, entry.contentRect.width)));
    seen.observe(ref.current);
    return () => seen.disconnect();
  }, []);
  return [ref, width] as const;
}

/* ---------- Horizontal score bars (0-100, higher is better) ---------- */

const scoreTone = (v: number) => (v >= 75 ? 'bg-emerald-500' : v >= 55 ? 'bg-amber-500' : 'bg-rose-500');

export function ScoreBars({ items }: { items: { key: string; label: string; value: number }[] }) {
  return (
    <ul className="space-y-2.5">
      {items.map(it => (
        <li key={it.key} className="grid grid-cols-[104px_minmax(0,1fr)_28px] items-center gap-3 text-sm">
          <span className="text-neutral-300">{it.label}</span>
          <span className="h-2 overflow-hidden rounded-full bg-white/10" aria-hidden>
            <span data-viz className={`block h-full rounded-full ${scoreTone(it.value)}`} style={{ width: `${Math.max(2, it.value)}%` }} />
          </span>
          <span className="text-right font-semibold tabular-nums" data-testid={`score-${it.key}`}>
            {Math.round(it.value)}
          </span>
        </li>
      ))}
    </ul>
  );
}

/** One score out of 100 as a ring. */
export function ScoreRing({ value, size = 88, testId }: { value: number | null | undefined; size?: number; testId?: string }) {
  const r = 42;
  const c = 2 * Math.PI * r;
  const color = value == null ? 'text-neutral-600' : value >= 75 ? 'text-emerald-400' : value >= 55 ? 'text-amber-400' : 'text-rose-400';
  return (
    <span className="relative inline-flex shrink-0 items-center justify-center" style={{ width: size, height: size }}>
      <svg viewBox="0 0 100 100" className="absolute inset-0 -rotate-90" aria-hidden>
        <circle cx={50} cy={50} r={r} fill="none" stroke="var(--viz-grid)" strokeWidth={9} />
        <circle data-viz cx={50} cy={50} r={r} fill="none" stroke="currentColor" strokeWidth={9} strokeLinecap="round" strokeDasharray={`${((value ?? 0) / 100) * c} ${c}`} className={color} />
      </svg>
      <span className="font-extrabold tabular-nums" style={{ fontSize: size * 0.3 }} data-testid={testId}>
        {value == null ? '–' : Math.round(value)}
      </span>
    </span>
  );
}

/* ---------- Rubric radar (0-10) ---------- */

export function RadarChart({ data, max = 10, size = 260, title }: { data: { label: string; value: number }[]; max?: number; size?: number; title: string }) {
  const c = size / 2;
  const r = size / 2 - 44;
  const point = (i: number, v: number) => {
    const a = (Math.PI * 2 * i) / data.length - Math.PI / 2;
    return [c + Math.cos(a) * r * (v / max), c + Math.sin(a) * r * (v / max)] as const;
  };
  const poly = data.map((d, i) => point(i, Math.max(0, Math.min(max, d.value))).join(',')).join(' ');
  return (
    <figure className="m-0">
      <svg viewBox={`0 0 ${size} ${size}`} className="mx-auto w-full max-w-[320px]" role="img" aria-label={title}>
        {[0.25, 0.5, 0.75, 1].map(f => (
          <polygon key={f} points={data.map((_, i) => point(i, max * f).join(',')).join(' ')} fill="none" stroke="var(--viz-grid)" />
        ))}
        {data.map((_, i) => {
          const [x, y] = point(i, max);
          return <line key={i} x1={c} y1={c} x2={x} y2={y} stroke="var(--viz-grid)" />;
        })}
        <polygon points={poly} fill="var(--viz-series-1)" fillOpacity={0.25} stroke="var(--viz-series-1)" strokeWidth={2} strokeLinejoin="round" />
        {data.map((d, i) => {
          const [x, y] = point(i, d.value);
          const [lx, ly] = point(i, max * 1.28);
          return (
            <g key={d.label}>
              <circle cx={x} cy={y} r={4} fill="var(--viz-series-1)" stroke="var(--viz-surface)" strokeWidth={2}>
                <title>{`${d.label}: ${d.value}/${max}`}</title>
              </circle>
              <text x={lx} y={ly} textAnchor="middle" dominantBaseline="middle" fontSize={12} fill="var(--viz-text-2)">
                {d.label}
              </text>
              <text x={lx} y={ly + 14} textAnchor="middle" dominantBaseline="middle" fontSize={12} fontWeight={700} fill="var(--viz-text)">
                {d.value}
              </text>
            </g>
          );
        })}
      </svg>
    </figure>
  );
}

/* ---------- Small multiples over time (one y-scale per panel, shared x) ---------- */

export interface TimelinePanel {
  key: string;
  label: string;
  unit: string;
  color: string; // CSS var
  points: { t: number; v: number | null }[];
  domain: [number, number];
  band?: [number, number]; // target band shading
}

export function TimelineChart({
  panels,
  duration,
  marks = [],
  boundaries = [],
  cursor,
  onSeek,
}: {
  panels: TimelinePanel[];
  duration: number;
  marks?: { t: number; label: string }[]; // e.g. fillers
  boundaries?: { t: number; label: string }[]; // slide changes
  cursor?: number | null; // audio playhead
  onSeek?: (t: number) => void;
}) {
  const [box, W] = useWidth();
  const PH = 64; // panel height
  const GAP = 18;
  const LEFT = W < 500 ? 96 : 128;
  const RIGHT = 12;
  const H = panels.length * (PH + GAP) + 24;
  const x = (t: number) => LEFT + (Math.max(0, Math.min(duration, t)) / Math.max(duration, 1)) * (W - LEFT - RIGHT);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [hover, setHover] = useState<number | null>(null);

  const valueAt = useMemo(
    () => (p: TimelinePanel, t: number) => {
      let best: { t: number; v: number | null } | null = null;
      for (const pt of p.points) if (!best || Math.abs(pt.t - t) < Math.abs(best.t - t)) best = pt;
      return best?.v ?? null;
    },
    [],
  );

  const toTime = (clientX: number) => {
    const rect = svgRef.current!.getBoundingClientRect();
    const px = ((clientX - rect.left) / rect.width) * W;
    return Math.max(0, Math.min(duration, ((px - LEFT) / (W - LEFT - RIGHT)) * duration));
  };

  const most = Math.floor((W - LEFT) / 80);
  const ticks = Array.from({ length: Math.min(most + 1, Math.floor(duration / 15) + 1) }, (_, i) => (i * duration) / Math.max(1, Math.min(most, Math.floor(duration / 15))));

  return (
    <div ref={box} className="relative">
      <svg
        ref={svgRef}
        viewBox={`0 0 ${W} ${H}`}
        className={`block w-full select-none ${onSeek ? 'cursor-pointer' : ''}`}
        role="img"
        aria-label="Pace and tone of voice over the take"
        onMouseMove={e => setHover(toTime(e.clientX))}
        onMouseLeave={() => setHover(null)}
        onClick={e => onSeek?.(toTime(e.clientX))}
      >
        {boundaries.map((b, i) => (
          <g key={i}>
            <line x1={x(b.t)} x2={x(b.t)} y1={0} y2={H - 20} stroke="var(--viz-grid)" strokeDasharray="3 3" />
            <text x={x(b.t) + 3} y={10} fontSize={12} fill="var(--viz-text-2)">
              {b.label}
            </text>
          </g>
        ))}
        {panels.map((p, i) => {
          const top = 16 + i * (PH + GAP);
          const y = (v: number) => top + PH - ((v - p.domain[0]) / (p.domain[1] - p.domain[0])) * PH;
          // Runs of consecutive values become lines; a lone value (gaps on both sides) becomes a dot.
          const segments: string[] = [];
          const dots: [number, number][] = [];
          let run: [number, number][] = [];
          const flush = () => {
            if (run.length === 1) dots.push(run[0]);
            else if (run.length > 1) segments.push(run.map(([px, py], k) => `${k ? 'L' : 'M'}${px.toFixed(1)},${py.toFixed(1)}`).join(''));
            run = [];
          };
          for (const pt of p.points) {
            if (pt.v == null) {
              flush();
              continue;
            }
            run.push([x(pt.t), y(Math.max(p.domain[0], Math.min(p.domain[1], pt.v)))]);
          }
          flush();
          return (
            <g key={p.key}>
              <text x={0} y={top + 12} fontSize={14} fill="var(--viz-text-2)">
                {p.label}
              </text>
              <text x={0} y={top + 28} fontSize={12} fill="var(--viz-text-2)">
                {p.unit}
              </text>
              {p.band && (
                <rect x={LEFT} width={W - LEFT - RIGHT} y={y(p.band[1])} height={y(p.band[0]) - y(p.band[1])} fill="var(--viz-grid)" />
              )}
              <line x1={LEFT} x2={W - RIGHT} y1={top + PH} y2={top + PH} stroke="var(--viz-grid)" />
              {segments.map((d, k) => (
                <path key={k} d={d} fill="none" stroke={p.color} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
              ))}
              {dots.map(([cx, cy], k) => (
                <circle key={k} cx={cx} cy={cy} r={4} fill={p.color} stroke="var(--viz-surface)" strokeWidth={2} />
              ))}
              {p.points.length === 0 && (
                <text x={LEFT + 8} y={top + PH / 2} fontSize={12} fill="var(--viz-text-2)">
                  not measured
                </text>
              )}
            </g>
          );
        })}
        {marks.map((m, i) => (
          <line key={i} x1={x(m.t)} x2={x(m.t)} y1={H - 26} y2={H - 18} stroke="var(--viz-text)" strokeWidth={2}>
            <title>{`${m.label} at ${m.t.toFixed(1)}s`}</title>
          </line>
        ))}
        {ticks.map((t, i) => (
          <text key={i} x={x(t)} y={H - 4} fontSize={12} fill="var(--viz-text-2)" textAnchor="middle">
            {`${Math.floor(t / 60)}:${String(Math.round(t % 60)).padStart(2, '0')}`}
          </text>
        ))}
        {cursor != null && <line x1={x(cursor)} x2={x(cursor)} y1={0} y2={H - 20} stroke="var(--viz-text)" strokeWidth={1} />}
        {hover != null && <line x1={x(hover)} x2={x(hover)} y1={0} y2={H - 20} stroke="var(--viz-text-2)" strokeWidth={1} strokeDasharray="2 2" />}
      </svg>
      {hover != null && (
        <div
          className="pointer-events-none absolute top-0 z-10 rounded-xl border border-white/10 bg-neutral-900 px-3 py-2 text-xs shadow-2xl"
          style={{ left: `${(x(hover) / W) * 100}%`, transform: `translateX(${x(hover) > W * 0.7 ? '-105%' : '8px'})` }}
        >
          <div className="tabular-nums text-neutral-400">{`${Math.floor(hover / 60)}:${String(Math.round(hover % 60)).padStart(2, '0')}`}</div>
          {panels.map(p => {
            const v = valueAt(p, hover);
            return (
              <div key={p.key} className="flex items-center gap-1.5 text-neutral-200">
                <span className="h-2 w-2 rounded-full" style={{ background: p.color }} aria-hidden />
                {p.label}: {v == null ? 'no reading' : `${Math.round(v * 10) / 10} ${p.unit}`}
              </div>
            );
          })}
          {onSeek && <div className="text-neutral-400">Click to play from here</div>}
        </div>
      )}
    </div>
  );
}

/* ---------- Trend across attempts (several 0-100 series on one shared scale) ---------- */

export interface TrendSeries {
  key: string;
  label: string;
  color: string;
  values: (number | null)[]; // one per attempt
}

export function TrendChart({
  labels,
  series,
  onSelect,
}: {
  labels: string[]; // per attempt, e.g. dates
  series: TrendSeries[];
  onSelect?: (index: number) => void;
}) {
  const [box, W] = useWidth();
  const H = 220;
  const L = 34;
  const R = 84;
  const T = 12;
  const B = 28;
  const n = labels.length;
  const x = (i: number) => (n <= 1 ? (L + W - R) / 2 : L + (i / (n - 1)) * (W - L - R));
  const y = (v: number) => T + (1 - v / 100) * (H - T - B);
  const [hover, setHover] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);

  const nearest = (clientX: number) => {
    const rect = svgRef.current!.getBoundingClientRect();
    const px = ((clientX - rect.left) / rect.width) * W;
    let best = 0;
    for (let i = 1; i < n; i++) if (Math.abs(x(i) - px) < Math.abs(x(best) - px)) best = i;
    return best;
  };

  // Names at the end of the lines, pushed apart when the lines meet.
  const ends = series.flatMap(s => (s.values[n - 1] == null ? [] : [{ s, y: y(s.values[n - 1]!) }])).sort((a, b) => a.y - b.y);
  ends.forEach((e, i) => i && (e.y = Math.max(e.y, ends[i - 1].y + 15)));
  const every = Math.ceil(n / Math.max(1, Math.floor((W - L - R) / 56)));

  return (
    <div ref={box} className="relative">
      {!n && <p>Your scores will draw a line here after your first take.</p>}
      <div className="mb-1 flex flex-wrap gap-4 text-sm text-neutral-400" aria-hidden>
        {series.map(s => (
          <span key={s.key} className="flex items-center gap-1">
            <span className="h-0.5 w-4 rounded" style={{ background: s.color }} /> {s.label}
          </span>
        ))}
      </div>
      <svg
        ref={svgRef}
        viewBox={`0 0 ${W} ${H}`}
        className="block w-full cursor-pointer"
        role="img"
        aria-label={`Scores across ${n} takes`}
        onMouseMove={e => n && setHover(nearest(e.clientX))}
        onMouseLeave={() => setHover(null)}
        onClick={e => n && onSelect?.(nearest(e.clientX))}
      >
        {[0, 25, 50, 75, 100].map(v => (
          <g key={v}>
            <line x1={L} x2={W - R} y1={y(v)} y2={y(v)} stroke="var(--viz-grid)" />
            <text x={L - 6} y={y(v)} fontSize={12} textAnchor="end" dominantBaseline="middle" fill="var(--viz-text-2)">
              {v}
            </text>
          </g>
        ))}
        {labels.map((l, i) =>
          i % every === 0 ? (
            <text key={i} x={x(i)} y={H - 8} fontSize={12} textAnchor="middle" fill="var(--viz-text-2)">
              {l}
            </text>
          ) : null,
        )}
        {series.map(s => {
          const pts = s.values.map((v, i) => (v == null ? null : ([x(i), y(v)] as const)));
          const d = pts.reduce((acc, p, i) => (p ? acc + `${acc && pts[i - 1] ? 'L' : 'M'}${p[0].toFixed(1)},${p[1].toFixed(1)}` : acc), '');
          return (
            <g key={s.key}>
              <path d={d} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
              {pts.map((p, i) => p && <circle key={i} cx={p[0]} cy={p[1]} r={hover === i ? 5 : 3.5} fill={s.color} stroke="var(--viz-surface)" strokeWidth={2} />)}
            </g>
          );
        })}
        {ends.map(e => (
          <text key={e.s.key} x={x(n - 1) + 9} y={e.y} fontSize={12} dominantBaseline="middle" fill="var(--viz-text)">
            {e.s.label} {Math.round(e.s.values[n - 1]!)}
          </text>
        ))}
        {hover != null && <line x1={x(hover)} x2={x(hover)} y1={T} y2={H - B} stroke="var(--viz-text-2)" strokeWidth={1} />}
      </svg>
      {hover != null && (
        <div
          className="pointer-events-none absolute top-6 z-10 rounded-xl border border-white/10 bg-neutral-900 px-3 py-2 text-xs shadow-2xl"
          style={{ left: `${(x(hover) / W) * 100}%`, transform: `translateX(${x(hover) > W * 0.6 ? '-105%' : '8px'})` }}
        >
          <div className="text-neutral-400">
            Take {hover + 1}, {labels[hover]}
          </div>
          {series.map(s => (
            <div key={s.key} className="flex items-center gap-1.5 text-neutral-200">
              <span className="h-2 w-2 rounded-full" style={{ background: s.color }} />
              {s.label}: {s.values[hover] == null ? 'no reading' : Math.round(s.values[hover]!)}
            </div>
          ))}
          <div className="text-neutral-400">Click to open the report</div>
        </div>
      )}
    </div>
  );
}
