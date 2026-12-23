import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { Loader2 } from 'lucide-react';

/** The recording only exists in this page until it is sent: warn before the page closes. */
export function useLeaveWarning(on: boolean) {
  useEffect(() => {
    if (!on) return;
    const warn = (e: BeforeUnloadEvent) => e.preventDefault();
    window.addEventListener('beforeunload', warn);
    return () => window.removeEventListener('beforeunload', warn);
  }, [on]);
}

/** Shown while a recording is sent. If that fails, the recording can be sent again or saved. */
export function Sending({ audio, title, error, onRetry }: { audio: Blob; title: string; error: string | null; onRetry: () => void }) {
  const [url, setUrl] = useState('');
  useEffect(() => {
    const u = URL.createObjectURL(audio);
    setUrl(u);
    return () => URL.revokeObjectURL(u);
  }, [audio]);
  return (
    <div className="flex min-h-full items-center justify-center p-4">
      {!error ? (
        <div className="text-center" role="status">
          <Loader2 className="mx-auto h-10 w-10 animate-spin text-purple-400" />
          <h1 className="mt-4">Sending your recording</h1>
          <p className="hint mt-1">Keep this page open. It takes a few seconds.</p>
        </div>
      ) : (
        <div className="card max-w-lg space-y-4" role="alert">
          <h1>Your recording was not sent</h1>
          <p>{error}</p>
          <p className="hint">It is still in this page. Send it again, or save it to your device before you leave.</p>
          <div className="flex flex-wrap gap-2">
            <button className="btn btn-primary" onClick={onRetry}>
              Send again
            </button>
            <a className="btn" href={url} download={`${title}.${/mp4/.test(audio.type) ? 'm4a' : 'webm'}`}>
              Save the recording
            </a>
            <Link to="/coach" className="btn btn-danger" onClick={e => window.confirm('Leave and lose this recording?') || e.preventDefault()}>
              Discard it
            </Link>
          </div>
        </div>
      )}
    </div>
  );
}
