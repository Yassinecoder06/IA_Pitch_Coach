import { create } from 'zustand';
import type { SensorFrame } from '@/lib/sensors/session';

interface SensorState extends SensorFrame {
  apply: (patch: SensorFrame) => void;
  reset: () => void;
}

const initial: SensorFrame = { voice: undefined };

/** The latest readings of the running take. */
export const useSensors = create<SensorState>(set => ({
  ...initial,
  apply: patch => set(patch),
  reset: () => set(initial),
}));
