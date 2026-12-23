import React, { useRef } from 'react';

/** Radio group drawn as one control; arrow keys move the choice. */
export function Choices<T extends string>({ label, value, options, onChange }: {
  label: string;
  value: T;
  options: { id: T; label: string }[];
  onChange: (id: T) => void;
}) {
  const group = useRef<HTMLDivElement | null>(null);
  const onKeyDown = (e: React.KeyboardEvent) => {
    const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
    if (!step) return;
    e.preventDefault();
    const next = (options.findIndex(o => o.id === value) + step + options.length) % options.length;
    onChange(options[next].id);
    (group.current?.children[next] as HTMLElement).focus();
  };
  return (
    <div ref={group} role="radiogroup" aria-label={label} className="segmented" onKeyDown={onKeyDown}>
      {options.map(o => (
        <button key={o.id} type="button" role="radio" aria-checked={o.id === value} tabIndex={o.id === value ? 0 : -1} onClick={() => onChange(o.id)}>
          {o.label}
        </button>
      ))}
    </div>
  );
}
