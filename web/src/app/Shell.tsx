import React, { Suspense, useEffect, useRef } from 'react';
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom';
import { Activity, Flame, Gamepad2, History, Layers, MessagesSquare, Moon, Presentation, Settings, Sun } from 'lucide-react';
import { Toast } from '@/components/Toast';
import { useResolvedTheme, useTheme } from '@/stores/theme';

const NAV = [
  { to: '/coach', label: 'Coach', icon: MessagesSquare },
  { to: '/practice', label: 'Practice', icon: Activity },
  { to: '/rehearse', label: 'Rehearse', icon: Presentation },
  { to: '/hot-seat', label: 'Hot seat', icon: Flame, desktop: true }, // eight items do not fit along a phone; Coach links to it
  { to: '/decks', label: 'Decks', icon: Layers },
  { to: '/history', label: 'History', icon: History },
  { to: '/arcade', label: 'Arcade', icon: Gamepad2 },
];

/** The icon rail on a computer; the same items along the bottom of a phone. */
export function Shell() {
  const theme = useResolvedTheme();
  const setTheme = useTheme(s => s.setChoice);
  const { pathname } = useLocation();
  const main = useRef<HTMLElement | null>(null);
  useEffect(() => {
    main.current?.scrollTo(0, 0); // braces matter: newer Chrome returns a promise here, which React would take for a cleanup
  }, [pathname]);
  const other = theme === 'dark' ? 'light' : 'dark';

  return (
    <div className="flex h-dvh flex-col-reverse overflow-hidden md:flex-row">
      <a href="#main" className="btn sr-only z-50 bg-panel focus:not-sr-only focus:absolute focus:left-4 focus:top-4">
        Skip to content
      </a>
      <nav
        className="no-print z-30 flex shrink-0 items-center border-t border-white/10 bg-neutral-950 px-1 pb-[env(safe-area-inset-bottom)] md:w-[84px] md:flex-col md:gap-1 md:border-r md:border-t-0 md:py-4"
        aria-label="Main"
      >
        <Link to="/coach" aria-label="AI Pitch Coach, home" className="mb-4 hidden md:block">
          <img src="/icon.svg" alt="" className="h-10 w-10" />
        </Link>
        {NAV.map(({ to, label, icon: Icon, desktop }) => (
          <NavLink
            key={to}
            to={to}
            className={({ isActive }) =>
              `${desktop ? 'hidden md:flex' : 'flex'} min-h-[56px] min-w-0 flex-1 flex-col items-center justify-center gap-1 rounded-xl text-[11px] font-medium md:w-[68px] md:flex-none md:text-xs ${
                isActive ? 'text-purple-300 md:bg-purple-600/20' : 'text-neutral-400 hover:text-white md:hover:bg-white/5'
              }`
            }
          >
            <Icon className="h-5 w-5" aria-hidden />
            {label}
          </NavLink>
        ))}
        <div className="flex flex-1 flex-col items-center gap-2 md:mt-auto md:flex-none">
          <button className="btn btn-quiet btn-icon hidden md:inline-flex" onClick={() => setTheme(other)} title={`Switch to ${other} theme`} aria-label={`Switch to ${other} theme`} data-testid="theme-toggle">
            {theme === 'dark' ? <Sun className="h-5 w-5" /> : <Moon className="h-5 w-5" />}
          </button>
          <NavLink
            to="/settings"
            className={({ isActive }) =>
              `flex min-h-[56px] w-full flex-col items-center justify-center gap-1 rounded-xl text-[11px] font-medium md:w-[68px] md:text-xs ${isActive ? 'text-purple-300 md:bg-purple-600/20' : 'text-neutral-400 hover:text-white md:hover:bg-white/5'}`
            }
          >
            <Settings className="h-5 w-5" aria-hidden />
            Settings
          </NavLink>
        </div>
      </nav>

      <main id="main" ref={main} tabIndex={-1} className="relative min-h-0 min-w-0 flex-1 overflow-y-auto outline-none">
        <Suspense fallback={<p className="p-6 text-neutral-400" role="status">Loading…</p>}>
          <Outlet />
        </Suspense>
      </main>
      <Toast />
    </div>
  );
}
