import React, { memo, useMemo, useState } from 'react';
import type { Rehearsal } from '@/lib/rehearsals';
import { fillerWords } from '@/lib/take';
import { attachesToPrevious } from '@/lib/words';

/** What was said, with fillers and weak wording marked. Clicking a word plays it. */
export const Transcript = memo(function Transcript({ r, playhead = null, onPlay, clamp }: {
  r: Rehearsal;
  playhead?: number | null;
  onPlay?: (t: number) => void;
  /** Long takes start folded. */
  clamp?: boolean;
}) {
  const fillers = useMemo(() => fillerWords(r), [r]);
  const tips = useMemo(() => new Map(r.analysis!.language.items.map(i => [i.word_index, i.tip])), [r]);
  const slideStarts = useMemo(() => new Map(r.segments.slice(1).map(s => [r.words.findIndex(w => w.start >= s.start), s.slide_idx])), [r]);
  const [open, setOpen] = useState(!clamp || r.words.length < 90);
  const words = open ? r.words : r.words.slice(0, 80);
  return (
    <div data-testid="transcript">
      <p className="leading-7" onClick={onPlay && (e => {
        const i = (e.target as HTMLElement).dataset.i;
        if (i != null) onPlay(r.words[Number(i)].start);
      })}>
        {words.map((w, i) => {
          const now = playhead != null && playhead >= w.start && playhead < Math.max(w.end, r.words[i + 1]?.start ?? 0);
          return (
            <React.Fragment key={i}>
              {i > 0 && !attachesToPrevious(w.w) && ' '}
              {slideStarts.has(i) && <span className="chip mx-1 py-0">Slide {slideStarts.get(i)! + 1}</span>}
              <span
                data-i={i}
                title={tips.get(i)}
                className={`rounded ${onPlay ? 'cursor-pointer hover:bg-white/10' : ''} ${fillers.has(i) ? 'filler bg-amber-500/20 px-0.5 text-amber-200' : ''} ${tips.has(i) ? 'underline decoration-sky-400 decoration-dotted decoration-2 underline-offset-4' : ''} ${now ? '!bg-purple-600 !text-[#fff]' : ''}`}
              >
                {w.w.trim()}
              </span>
            </React.Fragment>
          );
        })}
        {!r.words.length && <span className="text-neutral-400">Nothing was said.</span>}
        {!open && '…'}
      </p>
      {!open && (
        <button className="mt-1 text-sm font-semibold text-purple-300 hover:underline" onClick={() => setOpen(true)}>
          Show the whole pitch
        </button>
      )}
    </div>
  );
});
