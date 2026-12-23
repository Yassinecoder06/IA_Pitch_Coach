import React, { useState } from 'react';
import { NavLink, useNavigate, useParams } from 'react-router-dom';
import { KeyRound, Languages, Lock, Palette, Plug, ShieldCheck } from 'lucide-react';
import { PageHeader } from '@/components/PageHeader';
import { Choices } from '@/components/ui/Choices';
import { LanguagePicker } from '@/components/ui/LanguagePicker';
import { api } from '@/lib/api';
import { errorText } from '@/lib/format';
import type { Account } from '@/lib/types';
import { useAuth } from '@/stores/auth';
import { useTheme, type ThemeChoice } from '@/stores/theme';
import { toast } from '@/stores/toast';
import { ConnectedApps } from './ConnectedApps';

const SECTIONS = [
  { id: 'apps', label: 'Connected apps', icon: Plug, view: ConnectedApps },
  { id: 'language', label: 'Pitch language', icon: Languages, view: LanguageSection },
  { id: 'appearance', label: 'Appearance', icon: Palette, view: AppearanceSection },
  { id: 'privacy', label: 'Recordings', icon: ShieldCheck, view: RecordingsSection },
  { id: 'passphrase', label: 'Passphrase', icon: KeyRound, view: PassphraseSection },
];

export function SettingsPage() {
  const { section } = useParams();
  const navigate = useNavigate();
  const lock = useAuth(s => s.lock);
  const current = SECTIONS.find(s => s.id === section) ?? SECTIONS[0];
  return (
    <div className="page">
      <PageHeader title="Settings">
        <button className="btn" onClick={() => lock().catch(e => toast(errorText(e), 'error'))}>
          <Lock className="h-4 w-4" /> Lock
        </button>
      </PageHeader>
      <div className="grid items-start gap-5 md:grid-cols-[210px_minmax(0,1fr)] lg:gap-8">
        <select className="field !mt-0 md:hidden" aria-label="Section" value={current.id} onChange={e => navigate(`/settings/${e.target.value}`)}>
          {SECTIONS.map(s => (
            <option key={s.id} value={s.id}>
              {s.label}
            </option>
          ))}
        </select>
        <nav className="hidden space-y-1 md:block" aria-label="Settings">
          {SECTIONS.map(({ id, label, icon: Icon }) => (
            <NavLink
              key={id}
              to={`/settings/${id}`}
              aria-current={id === current.id ? 'page' : undefined}
              className={`flex min-h-[44px] items-center gap-3 rounded-xl px-3 text-sm font-medium ${id === current.id ? 'bg-purple-600/20 text-purple-200' : 'text-neutral-400 hover:bg-white/5 hover:text-white'}`}
            >
              <Icon className="h-5 w-5" aria-hidden /> {label}
            </NavLink>
          ))}
        </nav>
        <div className="min-w-0 max-w-3xl space-y-5">
          <current.view />
        </div>
      </div>
    </div>
  );
}

function useSave() {
  const update = useAuth(s => s.update);
  return (patch: Partial<Account>) => update(patch).then(() => toast('Saved.')).catch(e => toast(errorText(e), 'error'));
}

function LanguageSection() {
  return (
    <section className="card space-y-4">
      <h2>The language you pitch in</h2>
      <LanguagePicker />
    </section>
  );
}

const THEMES: { id: ThemeChoice; label: string }[] = [
  { id: 'dark', label: 'Dark' },
  { id: 'light', label: 'Light' },
  { id: 'system', label: 'Same as my device' },
];

function AppearanceSection() {
  const { choice, setChoice } = useTheme();
  return (
    <section className="card space-y-4">
      <h2>Theme</h2>
      <Choices label="Theme" value={choice} options={THEMES} onChange={setChoice} />
    </section>
  );
}

function RecordingsSection() {
  const account = useAuth(s => s.account!);
  const save = useSave();
  return (
    <section className="card space-y-5">
      <h2>Recordings</h2>
      <label className="flex gap-3">
        <input
          type="checkbox"
          className="mt-1"
          checked={account.keep_recordings}
          onChange={e => {
            if (!e.target.checked && !window.confirm('Stop keeping audio? The recordings you have now are deleted. Reports stay.')) return;
            void save({ keep_recordings: e.target.checked });
          }}
        />
        <span>
          <strong className="block">Keep the audio of my takes</strong>
          <span className="hint">So you can play them back from the report.</span>
        </span>
      </label>
      {account.keep_recordings && (
        <label className="label max-w-xs">
          Delete audio after
          <select className="field" value={account.recording_retention_days ?? ''} onChange={e => void save({ recording_retention_days: e.target.value ? Number(e.target.value) : null })}>
            <option value="">Never</option>
            {[7, 30, 90, 365].map(d => (
              <option key={d} value={d}>
                {d} days
              </option>
            ))}
          </select>
        </label>
      )}
      <p className="well hint">
        Your audio is sent to a transcription service to be written down. Reports and transcripts stay until you delete
        them.
      </p>
    </section>
  );
}

function PassphraseSection() {
  const [current, setCurrent] = useState('');
  const [next, setNext] = useState('');
  const [busy, setBusy] = useState(false);
  return (
    <section className="card space-y-4">
      <h2>Change your passphrase</h2>
      <form
        className="max-w-md space-y-3"
        onSubmit={async e => {
          e.preventDefault();
          setBusy(true);
          try {
            await api.changePassphrase(current, next);
            setCurrent('');
            setNext('');
            toast('Passphrase changed. Other devices and chat apps have to sign in again.');
          } catch (err) {
            toast(errorText(err), 'error');
          } finally {
            setBusy(false);
          }
        }}
      >
        <label className="label">
          Current passphrase
          <input className="field" type="password" required autoComplete="current-password" value={current} onChange={e => setCurrent(e.target.value)} />
        </label>
        <label className="label">
          New passphrase, 10 characters or more
          <input className="field" type="password" required minLength={10} autoComplete="new-password" value={next} onChange={e => setNext(e.target.value)} />
        </label>
        <button className="btn" disabled={busy}>
          Change passphrase
        </button>
      </form>
    </section>
  );
}
