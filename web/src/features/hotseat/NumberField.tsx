/** A whole number the speaker can clear and retype; the browser enforces the limits when the form is sent. */
export function NumberField({ label, value, min, max, step = 1, onChange }: {
  label: string;
  value: string;
  min: number;
  max: number;
  step?: number;
  onChange: (value: string) => void;
}) {
  return (
    <label className="label">
      {label}
      <input className="field" type="number" inputMode="numeric" required min={min} max={max} step={step} value={value} onChange={e => onChange(e.target.value)} />
      <span className="mt-1 block text-xs font-normal text-neutral-400">{min} to {max}</span>
    </label>
  );
}

export const within = (value: string, { min, max }: { min: number; max: number }) => Number.isInteger(Number(value)) && Number(value) >= min && Number(value) <= max;
