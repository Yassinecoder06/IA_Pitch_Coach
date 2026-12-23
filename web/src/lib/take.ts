import { clock, count } from './format';
import type { Rehearsal, RehearsalSummary } from './rehearsals';

/** "2:31 at 148 words a minute, with 6 fillers." */
export function takeLine(r: Rehearsal): string {
  const a = r.analysis!;
  const fillers = a.fillers.count ? `with ${count(a.fillers.count, 'filler')}` : 'without a single filler';
  return `${clock(r.duration_sec)} at ${Math.round(a.pace.wpm)} words a minute, ${fillers}.`;
}

/** Word positions covered by a filler. */
export function fillerWords(r: Rehearsal): Set<number> {
  const set = new Set<number>();
  for (const f of r.analysis!.fillers.items) {
    for (let i = f.word_index; i < r.words.length && r.words[i].start < f.end; i++) set.add(i);
  }
  return set;
}

export const STATUS_TEXT: Record<RehearsalSummary['status'], string> = {
  ready: 'Not recorded',
  processing: 'Being analysed',
  done: 'Ready',
  failed: 'Not analysed',
};
