import { useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { Check, X } from 'lucide-react';
import { api } from '@/lib/api';
import { errorText } from '@/lib/format';

/** A chat app sent the speaker here to allow the connection. */
export function ConsentPage() {
  const id = useSearchParams()[0].get('request') ?? '';
  const { data, error } = useQuery({ queryKey: ['consent', id], queryFn: () => api.consentRequest(id), retry: false });
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState<string | null>(null);

  async function decide(approve: boolean) {
    setBusy(true);
    try {
      window.location.assign((await api.decide(id, approve)).redirect);
    } catch (e) {
      setFailed(errorText(e));
      setBusy(false);
    }
  }

  const problem = failed ?? (error ? errorText(error) : null);
  return (
    <main className="flex min-h-dvh items-center justify-center p-4">
      <div className="card w-full max-w-md space-y-5 sm:!p-7">
        <img src="/icon.svg" alt="" className="h-12 w-12" />
        {problem ? (
          <>
            <h1>Not connected</h1>
            <p role="alert" className="text-neutral-300">
              {problem}
            </p>
          </>
        ) : !data ? (
          <p role="status">Loading…</p>
        ) : (
          <>
            <h1>Let {data.app} coach you?</h1>
            <ul className="space-y-2.5">
              {['Read your takes, scores, goals and decks', 'Save its feedback on your takes', 'Write and change decks'].map(t => (
                <li key={t} className="flex gap-2.5">
                  <Check className="mt-0.5 h-5 w-5 shrink-0 text-emerald-300" aria-hidden /> {t}
                </li>
              ))}
              <li className="flex gap-2.5 text-neutral-400">
                <X className="mt-0.5 h-5 w-5 shrink-0" aria-hidden /> It cannot hear your recordings, delete anything or see your passphrase
              </li>
            </ul>
            <p className="well text-sm text-neutral-300">
              You will be sent back to <strong className="text-white">{data.host}</strong>. Only allow this if you just started it there yourself.
            </p>
            <div className="grid gap-2">
              <button className="btn btn-primary min-h-[46px]" disabled={busy} onClick={() => void decide(true)}>
                Allow {data.app}
              </button>
              <button className="btn" disabled={busy} onClick={() => void decide(false)}>
                Do not allow
              </button>
            </div>
          </>
        )}
      </div>
    </main>
  );
}
