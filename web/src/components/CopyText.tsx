import { useState } from 'react';
import { Check, Copy } from 'lucide-react';
import { toast } from '@/stores/toast';

async function copy(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    toast('Your browser blocked copying. Select the text instead.', 'error');
    return false;
  }
}

/** Text to take somewhere else, with a button that copies it. */
export function CopyText({ text, label, code }: { text: string; label: string; code?: boolean }) {
  const [copied, setCopied] = useState(false);
  return (
    <div className="flex items-center gap-2 rounded-xl border border-white/10 bg-neutral-950/60 py-1.5 pl-3 pr-1.5">
      <span className={`min-w-0 flex-1 select-all break-words text-sm ${code ? 'font-mono text-[13px]' : ''}`}>{text}</span>
      <button
        type="button"
        className="btn btn-quiet shrink-0 px-3"
        aria-label={`${copied ? 'Copied' : 'Copy'}: ${label}`}
        onClick={async () => {
          if (!(await copy(text))) return;
          setCopied(true);
          setTimeout(() => setCopied(false), 2000);
        }}
      >
        {copied ? <Check className="h-4 w-4 text-emerald-300" /> : <Copy className="h-4 w-4" />}
        <span className="hidden sm:inline">{copied ? 'Copied' : 'Copy'}</span>
      </button>
    </div>
  );
}

/** A coach action. The coach lives in the speaker's chat app, so the button copies what to say there. */
export function AskButton({ prompt, children, className = '' }: { prompt: string; children: React.ReactNode; className?: string }) {
  return (
    <button type="button" className={`btn ${className}`} onClick={async () => (await copy(prompt)) && toast('Copied. Paste it in Claude, ChatGPT or Gemini.')}>
      {children}
    </button>
  );
}
