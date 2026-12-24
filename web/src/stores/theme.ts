import { useSyncExternalStore } from 'react';
import { create } from 'zustand';

export type ThemeChoice = 'dark' | 'light' | 'system';

/** Shared with the inline script in index.html, which applies the theme before first paint. */
const STORAGE_KEY = 'pitch-coach-theme';
const media = typeof window !== 'undefined' ? window.matchMedia('(prefers-color-scheme: light)') : null;

function readChoice(): ThemeChoice {
  try {
    const v = localStorage.getItem(STORAGE_KEY);
    return v === 'light' || v === 'dark' || v === 'system' ? v : 'light';
  } catch {
    return 'light';
  }
}

const resolve = (choice: ThemeChoice): 'dark' | 'light' => (choice === 'system' ? (media?.matches ? 'light' : 'dark') : choice);

function apply(choice: ThemeChoice) {
  document.documentElement.dataset.theme = resolve(choice);
}

/** Cross-fade the whole screen as one picture (timing in index.css). Instant where that is unsupported or unwanted. */
function fade(change: () => void) {
  if (!document.startViewTransition || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return change();
  // A second switch during the fade skips the first one, which rejects `ready`; the change itself still happens.
  document.startViewTransition(change).ready.catch(() => {});
}

interface ThemeState {
  choice: ThemeChoice;
  setChoice: (choice: ThemeChoice) => void;
}

export const useTheme = create<ThemeState>(set => ({
  choice: readChoice(),
  setChoice: choice => {
    try {
      localStorage.setItem(STORAGE_KEY, choice);
    } catch {
      // Private mode or blocked storage: the choice still applies for this visit.
    }
    fade(() => {
      apply(choice);
      set({ choice });
    });
  },
}));

apply(useTheme.getState().choice);
media?.addEventListener('change', () => {
  if (useTheme.getState().choice === 'system') fade(() => apply('system'));
});

const subscribe = (changed: () => void) => {
  const off = useTheme.subscribe(changed);
  media?.addEventListener('change', changed);
  return () => {
    off();
    media?.removeEventListener('change', changed);
  };
};

/** The theme on screen now, with "same as my device" worked out. */
export const useResolvedTheme = () => useSyncExternalStore(subscribe, () => resolve(useTheme.getState().choice));
