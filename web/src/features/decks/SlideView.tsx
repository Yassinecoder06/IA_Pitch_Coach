import { decksApi, type Slide } from '@/lib/decks';

const KIND: Record<string, string> = {
  hook: 'Hook', problem: 'Problem', solution: 'Solution', product: 'Product', market: 'Market', business_model: 'Business model', traction: 'Traction',
  competition: 'Competition', team: 'Team', financials: 'Financials', ask: 'The ask', closing: 'Closing',
};

/** A slide at 16:9: the uploaded page, or a clean template. Its text scales with its width, so a thumbnail is the slide made small. */
export function SlideView({ deckId, slide, version = '' }: { deckId: string; slide: Slide; version?: string }) {
  const frame = 'aspect-video w-full overflow-hidden rounded-lg ring-1 ring-black/10';
  if (slide.has_image) {
    return (
      <div className={`${frame} bg-[#fff]`}>
        <img src={decksApi.imageUrl(deckId, slide.idx, version)} alt={slide.title || `Slide ${slide.idx + 1}`} className="h-full w-full object-contain" draggable={false} />
      </div>
    );
  }
  return (
    <div className={`${frame} bg-gradient-to-br from-[#ffffff] to-[#ece9f6] text-[#1b1530] [container-type:inline-size]`} role="img" aria-label={slide.title || `Slide ${slide.idx + 1}`}>
      <div className="flex h-full flex-col justify-center border-l-[1.2cqw] border-[#7c3aed] p-[6cqw]">
        {slide.kind && KIND[slide.kind] && <p className="mb-[1.2cqw] text-[2.4cqw] font-semibold text-[#6d28d9]">{KIND[slide.kind]}</p>}
        <p className="text-[6cqw] font-extrabold leading-[1.1] tracking-tight">{slide.title || 'Untitled slide'}</p>
        {slide.bullets.length > 0 && (
          <ul className="mt-[3cqw] list-disc space-y-[1cqw] pl-[4cqw] text-[3.2cqw] leading-snug">
            {slide.bullets.map((b, i) => (
              <li key={i}>{b}</li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
