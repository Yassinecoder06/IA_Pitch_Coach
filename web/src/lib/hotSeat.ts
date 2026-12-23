import { request } from './api';

/** The same limits as backend/rehearsals/hot_seat.py. */
export const QUESTIONS = { min: 1, max: 10 };
export const SECONDS = { min: 15, max: 180 };

export interface HotSeatSummary {
  id: string;
  title: string;
  seconds: number;
  questions: number;
  rounds: number;
  created_at: string;
}

export interface AnswerReview {
  question_number: number;
  verdict: 'answered' | 'partly' | 'dodged';
  feedback: string;
  better_answer: string | null;
}

export interface Round {
  id: string;
  status: 'processing' | 'done' | 'failed';
  error: string | null;
  has_audio: boolean;
  created_at: string;
  answers: { question_number: number; start: number; said: string; seconds: number; started_after: number | null; wpm: number | null; fillers: number }[];
  review: { summary: string; answers: AnswerReview[]; source: string } | null;
}

export interface HotSeat {
  id: string;
  title: string;
  seconds: number;
  questions: string[];
  source: string;
  created_at: string;
  /** Newest first. */
  rounds: Round[];
}

export const hotSeatApi = {
  list: () => request<{ hot_seats: HotSeatSummary[] }>('/hot-seats'),
  get: (id: string) => request<HotSeat>(`/hot-seats/${id}`),
  answer: (id: string, audio: Blob, info: { seconds: number; events: { index: number; t: number }[] }) => {
    const form = new FormData();
    form.append('audio', audio, 'answers');
    form.append('info', JSON.stringify(info));
    return request<{ ok: boolean }>(`/hot-seats/${id}/rounds`, { method: 'POST', body: form });
  },
  remove: (id: string) => request<{ ok: boolean }>(`/hot-seats/${id}`, { method: 'DELETE' }),
};
