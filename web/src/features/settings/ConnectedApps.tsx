import React, { useState } from 'react';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { AlertTriangle, KeyRound, Plug } from 'lucide-react';
import { CopyText } from '@/components/CopyText';
import { Choices } from '@/components/ui/Choices';
import { api, type ConnectStatus } from '@/lib/api';
import { dayAndTime, errorText } from '@/lib/format';
import { toast } from '@/stores/toast';

const ASK = [
  'How did my last pitch go?',
  'Play an investor who just heard my pitch. One question at a time.',
  'What changed between my last two takes?',
  'Write me a 3 minute deck in Pitch Coach. Ask me about my company first.',
];

type AppId = 'claude' | 'chatgpt' | 'gemini' | 'code';
const APPS: { id: AppId; label: string }[] = [
  { id: 'claude', label: 'Claude' },
  { id: 'chatgpt', label: 'ChatGPT' },
  { id: 'gemini', label: 'Gemini' },
  { id: 'code', label: 'Coding tools' },
];

/** The MCP side: the address, how to add it to each app, who is connected, and tokens for apps that cannot sign in. */
export function ConnectedApps() {
  const { data, error } = useQuery({ queryKey: ['connections'], queryFn: api.connections, refetchOnWindowFocus: 'always' });
  const [app, setApp] = useState<AppId>('claude');
  if (error) return <p role="alert">{errorText(error)}</p>;
  if (!data) return <p role="status" className="text-neutral-400">Loading…</p>;

  return (
    <>
      <section className="card space-y-4">
        <div>
          <h2>Connect your coach</h2>
          <p className="hint mt-1">Your AI app reads your takes from this address, coaches you and saves its advice here. Once connected it works on your phone too.</p>
        </div>
        <CopyText label="server address" text={data.server_url} code />
        {!data.reachable && (
          <p role="alert" className="flex gap-3 rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-sm text-amber-200">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0" aria-hidden />
            <span>
              Claude, ChatGPT and Gemini need a public https address, and this one is not. Put this site online with a Cloudflare tunnel; the README has
              the steps. Coding tools on this computer already work.
            </span>
          </p>
        )}
        <Choices label="Your app" value={app} options={APPS} onChange={setApp} />
        <Steps app={app} url={data.server_url} />
      </section>

      <Connected apps={data.apps} />

      <section className="card space-y-3">
        <h2>Then ask it</h2>
        {ASK.map(text => (
          <CopyText key={text} label={text} text={text} />
        ))}
        <p className="hint">It cannot hear you pitch. It reads your words and the measurements, so record the take here first.</p>
      </section>

      <Token url={data.server_url} />
    </>
  );
}

function Steps({ app, url }: { app: AppId; url: string }) {
  const list = 'list-decimal space-y-2 pl-5 text-sm leading-relaxed';
  if (app === 'code') {
    return (
      <div className="space-y-3 text-sm">
        <Snippet name="Claude Code" text={`claude mcp add --transport http pitch-coach ${url}`} />
        <Snippet name="Codex" text={`codex mcp add pitch-coach --url ${url}`} />
        <Snippet name="Gemini CLI" text={`gemini mcp add --transport http pitch-coach ${url}`} />
        <Snippet name="Cursor, in ~/.cursor/mcp.json" text={JSON.stringify({ mcpServers: { 'pitch-coach': { url } } })} />
        <p className="hint">The tool opens this site in your browser, where you allow it.</p>
      </div>
    );
  }
  return (
    <div className="space-y-3">
      <ol className={list}>
        {app === 'claude' && (
          <>
            <li>
              On the web, open <a className="link" href="https://claude.ai/customize/connectors" target="_blank" rel="noreferrer">Claude's connectors</a>.
            </li>
            <li>Add a custom connector and paste the address.</li>
          </>
        )}
        {app === 'chatgpt' && (
          <>
            <li>On the web, open Settings and look for apps or plugins.</li>
            <li>Add a custom one and paste the address. An admin may have to do this.</li>
          </>
        )}
        {app === 'gemini' && (
          <>
            <li>On the web, open Settings and find connected apps.</li>
            <li>Add a custom app and paste the address.</li>
          </>
        )}
        <li>When it sends you here, enter your passphrase and allow it.</li>
      </ol>
      <p className="hint">
        {app === 'claude' && 'Works on every plan. The free plan holds one connector.'}
        {app === 'chatgpt' && 'OpenAI offers custom connections on Business, Enterprise and Edu. Personal plans may not have them.'}
        {app === 'gemini' && 'For now: adults in the United States, in English, with a personal account.'}
      </p>
    </div>
  );
}

function Snippet({ name, text }: { name: string; text: string }) {
  return (
    <div>
      <p className="label mb-1.5">{name}</p>
      <CopyText label={name} text={text} code />
    </div>
  );
}

function Connected({ apps }: { apps: ConnectStatus['apps'] }) {
  const qc = useQueryClient();
  if (!apps.length) return null;
  return (
    <section className="card" data-testid="connected-apps">
      <h2 className="mb-2">Connected</h2>
      <ul className="divide-y divide-white/10">
        {apps.map(a => (
          <li key={a.client_id} className="flex items-center gap-3 py-3 last:pb-0">
            <span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-emerald-500/15 text-emerald-300">
              {a.token ? <KeyRound className="h-5 w-5" aria-hidden /> : <Plug className="h-5 w-5" aria-hidden />}
            </span>
            <div className="min-w-0 flex-1">
              <p className="truncate font-semibold">{a.app}</p>
              <p className="hint">{a.token ? `Access token, made ${dayAndTime(a.last_used_at)}` : `Last signed in ${dayAndTime(a.last_used_at)}`}</p>
            </div>
            <button
              className="btn btn-danger"
              aria-label={`Disconnect ${a.app}`}
              onClick={async () => {
                if (!window.confirm(`Disconnect ${a.app}? It will no longer be able to read your takes.`)) return;
                try {
                  await api.disconnect(a.client_id);
                  await qc.invalidateQueries({ queryKey: ['connections'] });
                } catch (e) {
                  toast(errorText(e), 'error');
                }
              }}
            >
              Disconnect
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}

function Token({ url }: { url: string }) {
  const qc = useQueryClient();
  const [name, setName] = useState('');
  const [made, setMade] = useState<{ name: string; token: string } | null>(null);
  const [busy, setBusy] = useState(false);
  return (
    <section className="card space-y-4" data-testid="tokens">
      <div>
        <h2>Access token</h2>
        <p className="hint mt-1">Only for apps that cannot open a sign-in page. It works for a year, or until you disconnect it.</p>
      </div>
      <form
        className="flex flex-wrap items-end gap-2"
        onSubmit={async e => {
          e.preventDefault();
          setBusy(true);
          try {
            setMade({ name: name.trim(), token: (await api.createToken(name)).token });
            setName('');
            await qc.invalidateQueries({ queryKey: ['connections'] });
          } catch (err) {
            toast(errorText(err), 'error');
          } finally {
            setBusy(false);
          }
        }}
      >
        <label className="label flex-1 basis-52">
          What is it for?
          <input className="field" required maxLength={80} placeholder="My script" value={name} onChange={e => setName(e.target.value)} />
        </label>
        <button className="btn min-h-[42px]" disabled={busy || !name.trim()}>
          Create token
        </button>
      </form>
      {made && (
        <div className="well space-y-3" role="status">
          <p className="text-sm font-medium text-amber-300">Copy the token for {made.name} now. It is not shown again, and anyone who has it can read your takes.</p>
          <CopyText label="access token" text={made.token} code />
          <Snippet name="Example, for Claude Code" text={`claude mcp add --transport http pitch-coach ${url} --header "Authorization: Bearer ${made.token}"`} />
        </div>
      )}
    </section>
  );
}
