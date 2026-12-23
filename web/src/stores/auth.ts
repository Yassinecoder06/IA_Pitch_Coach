import { create } from 'zustand';
import type { Account } from '@/lib/types';
import { api } from '@/lib/api';
import { queryClient } from '@/lib/queryClient';

interface AuthState {
  /** undefined while the first check is running, null when locked. */
  account: Account | null | undefined;
  setAccount: (account: Account | null) => void;
  update: (patch: Partial<Account>) => Promise<void>;
  lock: () => Promise<void>;
}

export const useAuth = create<AuthState>((set, get) => ({
  account: undefined,
  setAccount: account => {
    if (account?.id !== get().account?.id) queryClient.clear(); // nothing stays on screen or in memory after locking
    set({ account });
  },
  update: async patch => set({ account: (await api.updateAccount(patch)).account }),
  lock: async () => {
    await api.lock();
    get().setAccount(null);
  },
}));
