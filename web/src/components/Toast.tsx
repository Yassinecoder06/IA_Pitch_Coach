import { useToast } from '@/stores/toast';

export function Toast() {
  const { message, tone } = useToast();
  return (
    <div aria-live="polite" className="no-print pointer-events-none fixed inset-x-4 bottom-24 z-50 flex justify-center md:bottom-6 md:justify-end">
      {message && (
        <p className={`rise-in flex max-w-md items-center gap-3 rounded-2xl border px-4 py-3 text-sm font-medium shadow-2xl ${tone === 'error' ? 'border-rose-500/40 bg-rose-950 text-rose-200' : 'border-purple-500/40 bg-neutral-900 text-white'}`}>
          <span className={`h-2 w-2 shrink-0 rounded-full ${tone === 'error' ? 'bg-rose-400' : 'bg-purple-400'}`} aria-hidden />
          {message}
        </p>
      )}
    </div>
  );
}
