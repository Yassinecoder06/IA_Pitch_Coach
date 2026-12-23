import React, { useRef, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { FileUp, Layers, ListOrdered, Loader2, Mic, Sparkles, Trash2 } from 'lucide-react';
import { AskButton } from '@/components/CopyText';
import { PageHeader } from '@/components/PageHeader';
import { decksApi, type DeckSummary, type Slide } from '@/lib/decks';
import { count, day, errorText } from '@/lib/format';
import { toast } from '@/stores/toast';
import { importDeckFile, parseOutline } from './importDeck';
import { SlideView } from './SlideView';

const SAMPLE_OUTLINE = `Shipping is eating your margin [25s]
- Small retailers overpay 30% on freight
> Open with the pain: a store owner losing a third of their margin.

FreightPilot pools the volume [35s]
- One account, carrier rates of a big brand
- Books the cheapest carrier automatically

Raising $1.5M seed [20s]
- 40 paying stores today, 500 by next year`;

export function DecksPage() {
  const qc = useQueryClient();
  const navigate = useNavigate();
  const { data, error } = useQuery({ queryKey: ['decks'], queryFn: decksApi.list });
  const [writing, setWriting] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState<string | null>(null);
  const file = useRef<HTMLInputElement | null>(null);

  async function run(label: string, fn: () => Promise<{ id: string }>) {
    setBusy(label);
    try {
      const deck = await fn();
      await qc.invalidateQueries({ queryKey: ['decks'] });
      navigate(`/decks/${deck.id}`);
    } catch (e) {
      toast(errorText(e), 'error');
    } finally {
      setBusy(null);
    }
  }
  const upload = (f?: File) => f && !busy && void run('Reading your file…', () => importDeckFile(f, setBusy));

  return (
    <div
      className={`min-h-full ${dragging ? 'bg-purple-600/10' : ''}`}
      onDragOver={e => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={e => !e.currentTarget.contains(e.relatedTarget as Node) && setDragging(false)}
      onDrop={e => {
        e.preventDefault();
        setDragging(false);
        upload(e.dataTransfer.files[0]);
      }}
    >
      <div className="page">
        <PageHeader title="Decks" hint="Bring your slides, write an outline, or let your coach draft a deck.">
          <AskButton prompt="Write me a 3 minute deck in Pitch Coach. Ask me about my company first.">
            <Sparkles className="h-4 w-4" /> Draft with AI
          </AskButton>
          <button className="btn" disabled={!!busy} aria-expanded={writing} onClick={() => setWriting(w => !w)}>
            <ListOrdered className="h-4 w-4" /> Write an outline
          </button>
          <button className="btn btn-primary" disabled={!!busy} onClick={() => file.current?.click()}>
            {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <FileUp className="h-4 w-4" />} {busy ?? 'Upload PDF or PPTX'}
          </button>
          <input
            ref={file}
            type="file"
            accept=".pdf,.pptx,application/pdf,application/vnd.openxmlformats-officedocument.presentationml.presentation"
            className="hidden"
            data-testid="deck-file"
            onChange={e => {
              upload(e.target.files?.[0]);
              e.target.value = '';
            }}
          />
          <span role="status" className="sr-only">
            {busy}
          </span>
        </PageHeader>

        {writing && <OutlineForm disabled={!!busy} onSubmit={(title, text) => run('Creating the deck…', () => decksApi.create(title, 'outline', parseOutline(text)))} />}
        {error && <p role="alert" className="text-rose-300">{errorText(error)}</p>}
        {data && data.decks.length === 0 && !writing && (
          <button className="flex w-full flex-col items-center gap-3 rounded-2xl border-2 border-dashed border-white/15 px-6 py-20 text-center hover:border-purple-500 hover:bg-purple-600/5" onClick={() => file.current?.click()}>
            <Layers className="h-12 w-12 text-purple-400" aria-hidden />
            <span className="text-xl font-bold">No decks yet</span>
            <span className="hint max-w-sm">Drop a PDF or PowerPoint here, or click to choose one. Each page becomes a slide you can rehearse with.</span>
          </button>
        )}
        <ul className="grid gap-5 sm:grid-cols-2 lg:grid-cols-3">{data?.decks.map(d => <DeckCard key={d.id} deck={d} />)}</ul>
      </div>
    </div>
  );
}

function DeckCard({ deck }: { deck: DeckSummary }) {
  const qc = useQueryClient();
  const full = useQuery({ queryKey: ['deck', deck.id], queryFn: () => decksApi.get(deck.id) });
  const remove = useMutation({
    mutationFn: () => decksApi.remove(deck.id),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['decks'] }),
    onError: e => toast(errorText(e), 'error'),
  });
  const cover = full.data?.slides[0];
  return (
    <li className="card flex flex-col gap-4">
      <Link to={`/decks/${deck.id}`} className="group block flex-1">
        {cover ? <SlideView deckId={deck.id} slide={cover} version={deck.updated_at} /> : <div className="aspect-video rounded-lg bg-white/5" />}
        <h2 className="mt-3 group-hover:text-purple-300">{deck.title}</h2>
        <p className="hint">
          {count(deck.slide_count, 'slide')}, updated {day(deck.updated_at)}
        </p>
      </Link>
      <div className="flex items-center gap-2">
        <Link to={`/rehearse?deck=${deck.id}`} className="btn btn-primary flex-1" aria-label={`Rehearse ${deck.title}`}>
          <Mic className="h-4 w-4" /> Rehearse
        </Link>
        <Link to={`/decks/${deck.id}`} className="btn" aria-label={`Edit ${deck.title}`}>
          Edit
        </Link>
        <button
          className="btn btn-danger btn-icon"
          aria-label={`Delete ${deck.title}`}
          onClick={() => window.confirm(`Delete “${deck.title}”? Takes you recorded with it stay.`) && remove.mutate()}
        >
          <Trash2 className="h-4 w-4" />
        </button>
      </div>
    </li>
  );
}

function OutlineForm({ disabled, onSubmit }: { disabled: boolean; onSubmit: (title: string, text: string) => void }) {
  const [title, setTitle] = useState('');
  const [text, setText] = useState(SAMPLE_OUTLINE);
  const slides = parseOutline(text);
  return (
    <form
      className="card grid gap-5 lg:grid-cols-2"
      onSubmit={e => {
        e.preventDefault();
        onSubmit(title.trim(), text);
      }}
    >
      <div className="space-y-4">
        <label className="label">
          Deck title
          <input className="field" required maxLength={200} value={title} onChange={e => setTitle(e.target.value)} />
        </label>
        <label className="label">
          Outline
          <textarea className="field h-64 font-mono leading-relaxed" value={text} onChange={e => setText(e.target.value)} />
        </label>
        <p className="hint">
          Leave a blank line between slides. The first line is the title, with its time in brackets: <strong>[30s]</strong>. Start bullets with{' '}
          <strong>-</strong> and what you will say with <strong>&gt;</strong>.
        </p>
        <button className="btn btn-primary" disabled={disabled || !slides.length}>
          Create {count(slides.length, 'slide')}
        </button>
      </div>
      <ol className="grid max-h-[480px] content-start gap-3 overflow-y-auto p-1 sm:grid-cols-2" aria-label="Preview">
        {slides.map((s, i) => (
          <li key={i}>
            <SlideView deckId="" slide={{ ...s, idx: i, has_image: false } as Slide} />
          </li>
        ))}
      </ol>
    </form>
  );
}
