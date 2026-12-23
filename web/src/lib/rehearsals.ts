import { request } from './api';
import type { Scorecard } from './types';
import type { PitchLanguage } from './language';
import type { TimedWord } from './words';

export type MetricKey =
  | 'pace' | 'fillers' | 'pauses' | 'vocal_variety' | 'energy'
  | 'language' | 'clarity' | 'timing';

export type Scores = Partial<Record<MetricKey, number | null>> & { delivery?: number | null; content?: number | null };

export interface Cue {
  id: string;
  kind: string;
  severity: 'critical' | 'warn' | 'info';
  slide_idx: number | null;
  t: number | null;
  message: string;
  evidence: string | null;
  value: unknown;
}

export interface SegmentStats {
  duration: number;
  budget: number | null;
  words: number;
  wpm: number;
  fillers: number;
  text: string;
}

export interface Feedback {
  scorecard: Scorecard;
  summary: string;
  strengths: string[];
  priorities: { title: string; detail: string; evidence: string[] }[];
  slide_feedback: { slide_idx: number; feedback: string; suggested_line: string | null }[];
  rewrite: { original: string; improved: string } | null;
  /** The chat app that wrote it. */
  source?: string;
  created_at?: string;
}

export interface LanguageItem {
  kind: string;
  text: string;
  word_index: number;
  t: number;
  tip: string;
}

export interface Analysis {
  duration: number;
  word_count: number;
  pace: { wpm: number; articulation_wpm: number; windows: { start: number; end: number; wpm: number }[]; variability: number };
  pauses: { count: number; per_minute: number; strategic: number; hesitation: number; long: number; longest: number; strategic_share: number; items: { start: number; end: number; duration: number; kind: string }[] };
  fillers: { count: number; per_minute: number; by_word: Record<string, number>; items: { filler: string; start: number; end: number; word_index: number }[] };
  prosody: { median_hz: number; range_st: number; monotone: boolean; dynamics_db: number; windows: { start: number; t?: number; range_st: number }[] };
  upspeak: { sentences_checked: number; rising: number; share: number; items: { word_index: number; t: number; rise_st: number }[] };
  language: { counts: Record<string, number>; hedges_per_minute: number; items: LanguageItem[] };
  clarity: { avg_confidence: number; key_terms_missing: string[] };
  scores: Scores;
  delivery_score: number | null;
  target_seconds: number | null;
}

export interface RehearsalSummary {
  id: string;
  deck_id: string | null;
  title: string;
  status: 'ready' | 'processing' | 'done' | 'failed';
  progress: string | null;
  target_seconds: number | null;
  duration_sec: number | null;
  overall_score: number | null;
  scores: Scores | null;
  cue_ids: string[];
  error: string | null;
  /** Language the take was spoken in. */
  language: 'en' | 'fr' | null;
  created_at: string;
  completed_at: string | null;
}

export interface Rehearsal extends RehearsalSummary {
  transcript: string | null;
  words: TimedWord[];
  analysis: Analysis | null;
  cues: Cue[];
  feedback: Feedback | null;
  segments: { slide_idx: number; start: number; end: number; stats: SegmentStats }[];
  has_audio: boolean;
}

export const METRIC_LABELS: Record<MetricKey, string> = {
  pace: 'Pace',
  fillers: 'Fillers',
  pauses: 'Pauses',
  vocal_variety: 'Vocal variety',
  energy: 'Vocal energy',
  language: 'Word choice',
  clarity: 'Clarity',
  timing: 'Timing',
};

export interface Comparison {
  a: Pick<RehearsalSummary, 'id' | 'title' | 'created_at' | 'deck_id' | 'overall_score'>;
  b: Pick<RehearsalSummary, 'id' | 'title' | 'created_at' | 'deck_id' | 'overall_score'>;
  scores: { metric: string; a: number | null; b: number | null; delta: number | null }[];
  facts: { metric: string; a: number | null; b: number | null; delta: number | null }[];
  cues: { id: string; status: 'resolved' | 'persisting' | 'new'; message: string }[];
  priorities: { a: string[]; b: string[] };
}

export interface Goal {
  id: string;
  metric: string;
  op: 'gte' | 'lte' | 'between';
  target: number;
  target_max: number | null;
  latest: number | null;
  recent_avg: number | null;
  status: 'met' | 'not_met' | 'no_data';
}

export interface TakeInfo {
  title: string;
  deck_id: string | null;
  target_seconds: number | null;
  language: PitchLanguage;
  slide_events: { index: number; t: number }[];
}

export const SCORE_LABELS: Record<string, string> = { overall: 'Overall', delivery: 'Delivery', content: 'Content', ...METRIC_LABELS };

/** Raw measurements: label, unit, and which direction is better (null = a target band). */
export const FACT_INFO: Record<string, { label: string; unit: string; better: 'up' | 'down' | null }> = {
  duration_s: { label: 'Length', unit: 'seconds', better: null },
  wpm: { label: 'Pace', unit: 'words a minute', better: null },
  fillers_per_min: { label: 'Fillers', unit: 'a minute', better: 'down' },
  pitch_range_st: { label: 'Pitch range', unit: 'semitones', better: 'up' },
  hedges_per_min: { label: 'Hedges', unit: 'a minute', better: 'down' },
};

export const rehearsalsApi = {
  submit: (audio: Blob, info: TakeInfo) => {
    const form = new FormData();
    form.append('audio', audio, 'take');
    form.append('info', JSON.stringify(info));
    return request<RehearsalSummary>('/rehearsals', { method: 'POST', body: form });
  },
  retry: (id: string) => request<{ ok: boolean }>(`/rehearsals/${id}/retry`, { method: 'POST' }),
  list: (deckId?: string) => request<{ rehearsals: RehearsalSummary[] }>(`/rehearsals${deckId ? `?deck_id=${deckId}` : ''}`),
  get: (id: string) => request<Rehearsal>(`/rehearsals/${id}`),
  remove: (id: string) => request<{ ok: boolean }>(`/rehearsals/${id}`, { method: 'DELETE' }),
  audioUrl: (id: string) => `/api/rehearsals/${id}/audio`,
  deleteAudio: (id: string) => request<{ ok: boolean }>(`/rehearsals/${id}/audio`, { method: 'DELETE' }),
  compare: (a: string, b: string) => request<Comparison>(`/rehearsals/compare?a=${a}&b=${b}`),
  goals: () => request<{ goals: Goal[]; metrics: string[]; ops: string[] }>('/rehearsals/goals'),
  addGoal: (g: { metric: string; op: string; target: number; target_max?: number | null }) =>
    request<Goal>('/rehearsals/goals', { method: 'POST', body: JSON.stringify(g) }),
  deleteGoal: (id: string) => request<{ ok: boolean }>(`/rehearsals/goals/${id}`, { method: 'DELETE' }),
};
