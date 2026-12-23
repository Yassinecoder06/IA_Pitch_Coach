import React from 'react';
import { AudioLines, Pause, Volume2 } from 'lucide-react';
import { useSensors } from '@/stores/sensors';

type Tone = 'good' | 'warn' | 'bad' | 'none';
const TEXT = { good: 'text-emerald-300', warn: 'text-amber-300', bad: 'text-rose-300', none: 'text-neutral-400' };
const RING = { good: 'border-emerald-500/40', warn: 'border-amber-500/50', bad: 'border-rose-500/60', none: 'border-white/10' };
const FILL = { good: 'bg-emerald-500', warn: 'bg-amber-500', bad: 'bg-rose-500', none: 'bg-purple-500' };

function Card({ icon: Icon, label, value, tip, tone, level, testId, className = '', children }: {
  icon: React.ElementType;
  label: string;
  value: string;
  tip: string;
  tone: Tone;
  /** 0-1, drawn as a bar. */
  level?: number;
  testId: string;
  className?: string;
  children?: React.ReactNode;
}) {
  return (
    <div className={`flex min-h-[128px] flex-col rounded-2xl border bg-panel p-3.5 transition-colors ${RING[tone]} ${className}`} data-testid={testId}>
      <p className="flex items-center gap-1.5 text-xs font-medium text-neutral-400">
        <Icon className="h-4 w-4" aria-hidden /> {label}
      </p>
      <p className={`mt-1.5 text-lg font-bold leading-tight ${TEXT[tone]}`}>{value}</p>
      {children}
      {level != null && (
        <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-white/10" aria-hidden>
          <div className={`h-full rounded-full transition-[width] ${FILL[tone]}`} style={{ width: `${Math.round(Math.min(1, Math.max(0, level)) * 100)}%` }} />
        </div>
      )}
      <p className="mt-auto pt-2 text-xs leading-snug text-neutral-400">{tip}</p>
    </div>
  );
}

function PitchLine({ values }: { values: number[] }) {
  const voiced = values.filter(v => v > 0);
  if (voiced.length < 2) return null;
  const lo = Math.min(...voiced);
  const hi = Math.max(...voiced, lo + 1);
  const pts = values.flatMap((v, i) => (v > 0 ? [`${(i / (values.length - 1)) * 100},${22 - ((v - lo) / (hi - lo)) * 20}`] : [])).join(' ');
  return (
    <svg viewBox="0 0 100 24" className="mt-1 h-6 w-full text-purple-400" preserveAspectRatio="none" aria-hidden>
      <polyline points={pts} fill="none" stroke="currentColor" strokeWidth="2" vectorEffect="non-scaling-stroke" />
    </svg>
  );
}

/** What the microphone hears right now, each with the one thing to do about it. */
export function Hud({ compact }: { compact?: boolean }) {
  const voice = useSensors(s => s.voice);
  const variety = !voice
    ? { value: 'Mic off', tone: 'none' as Tone, tip: 'Speak to see your melody.' }
    : !voice.pitchRangeSt
    ? { value: 'Listening', tone: 'none' as Tone, tip: 'Speak to see your melody.' }
    : voice.monotone
      ? { value: 'Flat', tone: 'bad' as Tone, tip: 'Lift your voice on the numbers that matter.' }
      : { value: 'Lively', tone: 'good' as Tone, tip: `${voice.pitchRangeSt.toFixed(1)} semitones of range.` };

  const level = voice ? (voice.levelDb + 60) / 50 : 0;
  return (
    <div className={`grid grid-cols-2 gap-3 ${compact ? '' : 'sm:grid-cols-3'}`} aria-live="off">
      <Card icon={AudioLines} label="Vocal variety" testId="hud-voice" className={compact ? 'col-span-2' : 'col-span-2 sm:col-span-1'} {...variety}>
        <PitchLine values={voice?.pitchTrail ?? []} />
      </Card>
      <Card icon={Volume2} label="Volume" testId="hud-volume" tone="none" value={!voice ? 'Mic off' : voice.speaking ? 'Speaking' : 'Quiet'} level={level} tip={voice?.energyRangeDb ? `${Math.round(voice.energyRangeDb)} dB between your loud and soft.` : 'Punch your key words.'} />
      <Card icon={Pause} label="Pauses" testId="hud-pauses" tone="none" value={String(voice?.pauseCount ?? 0)} tip="Pause for a beat after each big point." />
    </div>
  );
}
