import React from 'react';
import { Link } from 'react-router-dom';
import { ChevronLeft } from 'lucide-react';

export function PageHeader({ title, hint, back, children }: { title: string; hint?: React.ReactNode; back?: { to: string; label: string }; children?: React.ReactNode }) {
  return (
    <header className="flex flex-wrap items-end justify-between gap-x-6 gap-y-4">
      <div className="min-w-0">
        {back && (
          <Link to={back.to} className="mb-1 inline-flex min-h-[32px] items-center gap-1 text-sm text-neutral-400 hover:text-white">
            <ChevronLeft className="h-4 w-4" aria-hidden /> {back.label}
          </Link>
        )}
        <h1 className="break-words">{title}</h1>
        {hint && <p className="hint mt-1 max-w-prose">{hint}</p>}
      </div>
      {children && <div className="flex flex-wrap items-center gap-2">{children}</div>}
    </header>
  );
}
