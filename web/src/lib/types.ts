import type { PitchLanguage } from './language';

export interface Account {
  id: string;
  language: PitchLanguage;
  keep_recordings: boolean;
  recording_retention_days: number | null;
}

export interface DimensionScore {
  score: number;
  feedback?: string;
}

export const CRITERIA = ['clarity', 'structure', 'persuasion', 'delivery', 'confidence', 'relevance'] as const;

export interface Scorecard {
  clarity: DimensionScore;
  structure: DimensionScore;
  persuasion: DimensionScore;
  delivery: DimensionScore;
  confidence: DimensionScore;
  relevance: DimensionScore;
  checklist?: Record<'hook' | 'problem' | 'solution' | 'market' | 'traction' | 'ask', boolean>;
}
