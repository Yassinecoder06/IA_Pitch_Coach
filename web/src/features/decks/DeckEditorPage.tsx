import React, { useEffect, useMemo, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { ArrowDown, ArrowUp, Check, ChevronLeft, Download, Mic, Plus, Save, Trash2 } from 'lucide-react';
import { CopyText } from '@/components/CopyText';
import { decksApi, type Deck, type Slide } from '@/lib/decks';
import { SlideView } from './SlideView';
import { clock, count, errorText } from '@/lib/format';
import { toast } from '@/stores/toast';

type Draft = Omit<Slide, 'idx'>;

const toDraft = (deck: Deck): Draft[] => deck.slides.map(({ idx: _idx, ...rest }) => rest);

export function DeckEditorPage() {
  const { deckId = '' } = useParams();
  const navigate = useNavigate();
  const qc = useQueryClient();
  const { data: deck, isLoading, error } = useQuery({ queryKey: ['deck', deckId], queryFn: () => decksApi.get(deckId) });
  const [title, setTitle] = useState('');
  const [slides, setSlides] = useState<Draft[]>([]);
  const [selected, setSelected] = useState(0);
  const [dirty, setDirty] = useState(false);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (deck) {
      setTitle(deck.title);
      setSlides(toDraft(deck));
      setDirty(false);
    }
  }, [deck]);

  const current = slides[selected];
  const totalBudget = useMemo(() => slides.reduce((s, x) => s + (x.time_budget_sec ?? 0), 0), [slides]);
  const critique = deck?.critique;

  // Unsaved edits live in this page only.
  useEffect(() => {
    if (!dirty) return;
    const warn = (e: BeforeUnloadEvent) => e.preventDefault();
    window.addEventListener('beforeunload', warn);
    return () => window.removeEventListener('beforeunload', warn);
  }, [dirty]);

  if (isLoading) return <p className="p-6 text-neutral-400" role="status">Loading…</p>;
  if (error || !deck) return <p className="p-6" role="alert">{errorText(error)}</p>;

  function patch(i: number, change: Partial<Draft>) {
    setSlides(list => list.map((s, k) => (k === i ? { ...s, ...change } : s)));
    setDirty(true);
  }

  function move(i: number, dir: -1 | 1) {
    const j = i + dir;
    if (j < 0 || j >= slides.length || slides.some(s => s.has_image)) return;
    setSlides(list => {
      const copy = [...list];
      [copy[i], copy[j]] = [copy[j], copy[i]];
      return copy;
    });
    setSelected(j);
    setDirty(true);
  }

  async function save() {
    setBusy(true);
    try {
      if (title.trim() && title !== deck!.title) await decksApi.rename(deckId, title.trim());
      const clean = slides.map(s => ({ ...s, bullets: s.bullets.map(b => b.trim()).filter(Boolean) }));
      const updated = await decksApi.replaceSlides(deckId, clean);
      qc.setQueryData(['deck', deckId], updated);
      qc.invalidateQueries({ queryKey: ['decks'] });
      setDirty(false);
      toast('Deck saved.');
      return true;
    } catch (e) {
      toast(errorText(e), 'error');
      return false;
    } finally {
      setBusy(false);
    }
  }

  const imageDeck = slides.some(s => s.has_image);
  const note = critique?.slides.find(c => c.slide_number === selected + 1);
  const words = critique?.density.find(d => d.slide_number === selected + 1)?.words;

  return (
    <div className="page">
      <header className="flex flex-wrap items-end gap-2">
        <div className="min-w-0 flex-1 basis-72">
          <Link to="/decks" className="inline-flex min-h-[32px] items-center gap-1 text-sm text-neutral-400 hover:text-white">
            <ChevronLeft className="h-4 w-4" aria-hidden /> Decks
          </Link>
          <input
            aria-label="Deck title"
            className="field !mt-0 !border-transparent !bg-transparent !px-0 !text-2xl !font-bold tracking-tight hover:!border-white/15 focus:!px-3"
            value={title}
            maxLength={200}
            onChange={e => {
              setTitle(e.target.value);
              setDirty(true);
            }}
          />
        </div>
        <button className="btn" onClick={() => void save()} disabled={!dirty || busy}>
          {dirty ? <Save className="h-4 w-4" /> : <Check className="h-4 w-4" />} {dirty ? 'Save changes' : 'Saved'}
        </button>
        <a className="btn" href={decksApi.exportUrl(deckId)}>
          <Download className="h-4 w-4" /> PPTX
        </a>
        <button
          className="btn btn-primary"
          onClick={async () => {
            if (!dirty || (await save())) navigate(`/rehearse?deck=${deckId}`);
          }}
        >
          <Mic className="h-4 w-4" /> Rehearse this deck
        </button>
      </header>

      <div className="grid items-start gap-5 lg:grid-cols-[180px_minmax(0,1fr)] xl:grid-cols-[180px_minmax(0,1fr)_300px]">
        <nav aria-label="Slides" className="min-w-0">
          <ol className="flex gap-3 overflow-x-auto p-1 lg:max-h-[70vh] lg:flex-col lg:overflow-y-auto">
            {slides.map((s, i) => (
              <li key={i} className="w-36 shrink-0 lg:w-auto">
                <button onClick={() => setSelected(i)} aria-current={i === selected} className="block w-full text-left">
                  <div className={`rounded-lg ${i === selected ? 'ring-[3px] ring-purple-500' : ''}`}>
                    <SlideView deckId={deckId} slide={{ ...s, idx: i }} version={deck.updated_at} />
                  </div>
                  <span className={`mt-1 block truncate text-sm ${i === selected ? 'font-semibold' : 'text-neutral-400'}`}>
                    {i + 1}. {s.title || 'Untitled'}
                  </span>
                </button>
              </li>
            ))}
          </ol>
          {!imageDeck && (
            <button
              className="btn mt-3 w-full"
              onClick={() => {
                setSlides(list => [...list, { kind: null, title: '', bullets: [], notes: '', text: '', has_image: false, time_budget_sec: 20 }]);
                setSelected(slides.length);
                setDirty(true);
              }}
            >
              <Plus className="h-4 w-4" /> Add slide
            </button>
          )}
        </nav>

        {current && (
          <section className="card min-w-0 space-y-5" aria-label={`Slide ${selected + 1}`}>
            <SlideView deckId={deckId} slide={{ ...current, idx: selected }} version={deck.updated_at} />
            <label className="label">
              Slide title
              <input className="field" value={current.title} maxLength={300} onChange={e => patch(selected, { title: e.target.value })} />
            </label>
            {!current.has_image && (
              <label className="label">
                Bullets, one per line
                <textarea className="field h-28" value={current.bullets.join('\n')} onChange={e => patch(selected, { bullets: e.target.value.split('\n') })} />
              </label>
            )}
            <label className="label">
              Speaker notes, shown on the teleprompter
              <textarea className="field h-36" value={current.notes} maxLength={6000} onChange={e => patch(selected, { notes: e.target.value })} />
            </label>
            <div className="flex flex-wrap items-end gap-3">
              <label className="label w-32">
                Time, in seconds
                <input
                  className="field"
                  type="number"
                  min={1}
                  max={3600}
                  value={current.time_budget_sec ?? ''}
                  onChange={e => patch(selected, { time_budget_sec: e.target.value ? Number(e.target.value) : null })}
                />
              </label>
              <p className="hint pb-2.5">{clock(totalBudget)} for the whole deck</p>
              {!imageDeck && (
                <div className="flex flex-wrap gap-2 sm:ml-auto">
                  <button className="btn btn-icon" aria-label="Move slide earlier" title="Move slide earlier" disabled={selected === 0} onClick={() => move(selected, -1)}>
                    <ArrowUp className="h-4 w-4" />
                  </button>
                  <button className="btn btn-icon" aria-label="Move slide later" title="Move slide later" disabled={selected === slides.length - 1} onClick={() => move(selected, 1)}>
                    <ArrowDown className="h-4 w-4" />
                  </button>
                  <button
                    className="btn btn-danger"
                    disabled={slides.length <= 1}
                    onClick={() => {
                      setSlides(list => list.filter((_, k) => k !== selected));
                      setSelected(s => Math.max(0, s - 1));
                      setDirty(true);
                    }}
                  >
                    <Trash2 className="h-4 w-4" /> Delete slide
                  </button>
                </div>
              )}
            </div>
          </section>
        )}

        <aside className="card space-y-4 lg:col-start-2 xl:col-start-auto" aria-label="Review">
          {critique ? (
            <div className="space-y-5 text-sm" data-testid="critique">
              <div>
                <h2 className="mb-1">Slide {selected + 1}</h2>
                {note?.issues.length || note?.suggestion ? (
                  <div className="space-y-2">
                    {note.issues.map((x, k) => <p key={k}>{x}</p>)}
                    {note.suggestion && <p className="font-medium text-purple-200">{note.suggestion}</p>}
                  </div>
                ) : (
                  <p>No notes on this slide.</p>
                )}
                {words != null && <p className={`mt-2 ${note?.density === 'too_dense' ? 'font-medium text-amber-300' : 'text-neutral-400'}`}>{count(words, 'word')} on the slide</p>}
              </div>
              <div>
                <h2 className="mb-1">The whole deck</h2>
                <p>{critique.overall}</p>
                {critique.missing_sections.length > 0 && <p className="mt-2 font-medium text-amber-300">Missing: {critique.missing_sections.join(', ')}.</p>}
                {critique.source && <p className="hint mt-2">Reviewed by {critique.source}</p>}
              </div>
            </div>
          ) : (
            <>
              <h2>Critique my slides</h2>
              <p className="hint">Ask Claude, ChatGPT or Gemini. It checks one idea per slide, too much text and missing parts. Its notes appear here.</p>
              <CopyText label="ask for a deck review" text={`Review my deck “${deck.title}” in Pitch Coach and save your notes.`} />
            </>
          )}
        </aside>
      </div>
    </div>
  );
}
