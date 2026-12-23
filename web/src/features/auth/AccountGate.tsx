import React, { useEffect, useState } from 'react';
import { api, AUTH_REQUIRED_EVENT } from '@/lib/api';
import { errorText } from '@/lib/format';
import { useAuth } from '@/stores/auth';
import { WelcomePage } from './WelcomePage';

/** Shows the app once it is unlocked, and the welcome page until then, at any address. */
export function AccountGate({ children }: { children: React.ReactNode }) {
  const { account, setAccount } = useAuth();
  const [configured, setConfigured] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .me()
      .then(r => {
        setConfigured(r.configured);
        setAccount(r.account);
      })
      .catch(e => setError(errorText(e)));
    const signedOut = () => setAccount(null);
    window.addEventListener(AUTH_REQUIRED_EVENT, signedOut);
    return () => window.removeEventListener(AUTH_REQUIRED_EVENT, signedOut);
  }, [setAccount]);

  useEffect(() => {
    if (account) setConfigured(true); // locking after the first setup asks for the passphrase, not for a code
  }, [account]);

  if (account) return <>{children}</>;
  if (account === null) return <WelcomePage configured={configured} />;
  if (!error) return null;
  return (
    <div className="card mx-auto mt-[20vh] max-w-md" role="alert">
      <h1>Pitch Coach is not answering</h1>
      <p className="my-4 text-neutral-300">{error}</p>
      <button className="btn btn-primary" onClick={() => window.location.reload()}>
        Try again
      </button>
    </div>
  );
}
