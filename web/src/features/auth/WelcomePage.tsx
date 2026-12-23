import React, { useState } from 'react';
import { useLocation } from 'react-router-dom';
import { AudioLines, Eye, EyeOff, MessagesSquare, Presentation } from 'lucide-react';
import { CopyText } from '@/components/CopyText';
import { Toast } from '@/components/Toast';
import { api } from '@/lib/api';
import { errorText } from '@/lib/format';
import { useAuth } from '@/stores/auth';

const POINTS = [
  { icon: Presentation, text: 'Rehearse with your own slides, on a laptop or a phone.' },
  { icon: AudioLines, text: 'See every filler, rushed line, pause and look away.' },
  { icon: MessagesSquare, text: 'Get coached by Claude, ChatGPT or Gemini, from the real numbers.' },
];

/** First run: the code from the server log and a new passphrase. After that: the passphrase, or a new code to reset it. */
export function WelcomePage({ configured }: { configured: boolean }) {
  const setAccount = useAuth(s => s.setAccount);
  const connecting = useLocation().pathname === '/connect/authorize';
  const [forgot, setForgot] = useState(false);
  const [form, setForm] = useState({ code: '', passphrase: '', again: '' });
  const [shown, setShown] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const choosing = !configured || forgot;
  const set = (key: keyof typeof form) => (e: React.ChangeEvent<HTMLInputElement>) => setForm(f => ({ ...f, [key]: e.target.value }));

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    if (choosing && form.passphrase !== form.again) {
      setError('The two passphrases are different.');
      return;
    }
    setBusy(true);
    setError(null);
    try {
      setAccount((choosing ? await api.setup(form.code, form.passphrase) : await api.unlock(form.passphrase)).account);
    } catch (err) {
      setError(errorText(err));
      setBusy(false);
    }
  }

  const title = !configured ? 'Set up your Pitch Coach' : forgot ? 'Choose a new passphrase' : connecting ? 'Unlock to connect your app' : 'Welcome back';
  return (
    <main className="mx-auto grid min-h-dvh max-w-5xl content-center items-center gap-10 px-4 py-10 sm:px-8 lg:grid-cols-[minmax(0,1fr)_400px] lg:gap-16">
      <div>
        <p className="flex items-center gap-3 text-lg font-bold">
          <img src="/icon.svg" alt="" className="h-11 w-11" /> AI Pitch Coach
        </p>
        <h1 className="mt-8 !text-3xl !leading-tight sm:!text-5xl">Practice your pitch until it lands.</h1>
        <ul className="mt-7 hidden space-y-4 sm:block">
          {POINTS.map(({ icon: Icon, text }) => (
            <li key={text} className="flex items-center gap-3 text-neutral-300">
              <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-purple-600/20 text-purple-300">
                <Icon className="h-5 w-5" aria-hidden />
              </span>
              {text}
            </li>
          ))}
        </ul>
      </div>

      <form onSubmit={submit} className="card min-w-0 space-y-4 sm:!p-7" aria-label={title}>
        <h2 className="!text-xl !font-bold">{title}</h2>
        {choosing && (
          <>
            <div className="space-y-2">
              <p className="hint">The setup code is in the server log. Run this where Pitch Coach runs, and use the last code it shows:</p>
              <CopyText label="command" text={'docker compose logs app | grep "setup code"'} code />
            </div>
            <label className="label">
              Setup code
              <input className="field font-mono uppercase tracking-widest placeholder:tracking-widest" required maxLength={40} autoComplete="off" spellCheck={false} placeholder="XXXX-XXXX" value={form.code} onChange={set('code')} />
            </label>
          </>
        )}
        <div>
          <label className="label" htmlFor="passphrase">
            {choosing ? 'New passphrase' : 'Passphrase'}
          </label>
          <div className="relative">
            <input
              id="passphrase"
              className="field pr-12"
              type={shown ? 'text' : 'password'}
              required
              minLength={choosing ? 10 : undefined}
              autoComplete={choosing ? 'new-password' : 'current-password'}
              aria-describedby={choosing ? 'passphrase-rule' : undefined}
              value={form.passphrase}
              onChange={set('passphrase')}
            />
            <button type="button" className="btn btn-quiet btn-icon absolute right-0.5 top-0" onClick={() => setShown(s => !s)} aria-label={shown ? 'Hide what I typed' : 'Show what I typed'}>
              {shown ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
            </button>
          </div>
          {choosing && (
            <p id="passphrase-rule" className="mt-1.5 text-xs text-neutral-400">
              10 characters or more. A few random words work well.
            </p>
          )}
        </div>
        {choosing && (
          <label className="label">
            Type it again
            <input className="field" type={shown ? 'text' : 'password'} required autoComplete="new-password" value={form.again} onChange={set('again')} />
          </label>
        )}
        {error && (
          <p role="alert" className="rounded-xl border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-sm text-rose-200">
            {error}
          </p>
        )}
        <button className="btn btn-primary min-h-[46px] w-full" disabled={busy}>
          {choosing ? 'Save passphrase' : 'Unlock'}
        </button>
        {configured && (
          <p className="text-center text-sm">
            <button
              type="button"
              className="link min-h-[40px]"
              onClick={() => {
                setForgot(f => !f);
                setForm({ code: '', passphrase: '', again: '' });
                setError(null);
              }}
            >
              {forgot ? 'I know my passphrase' : 'Forgot your passphrase?'}
            </button>
          </p>
        )}
        {forgot && <p className="hint text-center">Your takes and decks stay. Other devices and chat apps have to sign in again.</p>}
      </form>
      <Toast />
    </main>
  );
}
