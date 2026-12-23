import type { Account } from './types';

const API_BASE = '/api';

export const AUTH_REQUIRED_EVENT = 'pitch-coach-auth-required';

export class ApiError extends Error {
  constructor(message: string, readonly status: number, readonly code?: string) {
    super(message);
  }
}

function errorMessage(data: any, status: number): string {
  const detail = data?.detail;
  if (typeof detail === 'string') return detail;
  if (detail?.error) return detail.error;
  if (Array.isArray(detail)) return detail.map((d: any) => String(d.msg).replace(/^Value error, /, '')).join(' '); // FastAPI validation errors
  return status >= 500 ? 'The server had a problem. Try again in a minute.' : `The server refused this (${status}).`;
}

export async function request<T>(endpoint: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers || {});
  if (!headers.has('Content-Type') && options.body && typeof options.body === 'string') {
    headers.set('Content-Type', 'application/json');
  }

  // The session lives in an HttpOnly cookie; the browser attaches it automatically.
  const response = await fetch(`${API_BASE}${endpoint}`, { ...options, headers, credentials: 'same-origin' }).catch(() => {
    throw new ApiError('No connection. Check your internet and try again.', 0);
  });

  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    const code: string | undefined = data?.detail?.code;
    if (response.status === 401 && code === 'auth_required') {
      window.dispatchEvent(new CustomEvent(AUTH_REQUIRED_EVENT));
    }
    throw new ApiError(errorMessage(data, response.status), response.status, code);
  }

  return response.json();
}

const post = (body?: unknown): RequestInit => ({ method: 'POST', body: JSON.stringify(body ?? {}) });

export interface ConnectStatus {
  server_url: string;
  /** False on plain http: chat apps refuse to connect. */
  reachable: boolean;
  apps: { client_id: string; app: string; last_used_at: string; /** Made here as an access token, not by signing in. */ token: boolean }[];
}

export const api = {
  me: () => request<{ /** A passphrase was chosen. */ configured: boolean; account: Account | null }>('/auth/me'),
  setup: (code: string, passphrase: string) => request<{ account: Account }>('/auth/setup', post({ code, passphrase })),
  unlock: (passphrase: string) => request<{ account: Account }>('/auth/unlock', post({ passphrase })),
  lock: () => request<{ ok: boolean }>('/auth/lock', post()),
  updateAccount: (patch: Partial<Account>) => request<{ account: Account }>('/auth/me', { method: 'PATCH', body: JSON.stringify(patch) }),
  changePassphrase: (current: string, next: string) => request<{ ok: boolean }>('/auth/passphrase', post({ current, new: next })),

  connections: () => request<ConnectStatus>('/connect'),
  createToken: (name: string) => request<{ token: string }>('/connect/tokens', post({ name })),
  disconnect: (clientId: string) => request<{ ok: boolean }>(`/connect/apps/${encodeURIComponent(clientId)}`, { method: 'DELETE' }),
  consentRequest: (id: string) => request<{ app: string; host: string }>(`/connect/requests/${encodeURIComponent(id)}`),
  decide: (id: string, approve: boolean) => request<{ redirect: string }>(`/connect/requests/${encodeURIComponent(id)}`, post({ approve })),
};
