import { useCallback, useEffect, useRef, useState } from 'react';
import { SensorSession, type SessionResult } from '@/lib/sensors/session';
import { errorText } from '@/lib/format';
import { useSensors } from '@/stores/sensors';

export interface TakeResult extends SessionResult {
  slide_events: { index: number; t: number }[];
}

/** One run of the microphone. Readings go to the sensor store; stop() returns the recording. */
export function useTake() {
  const [phase, setPhase] = useState<'idle' | 'starting' | 'live'>('idle');
  const [error, setError] = useState<string | null>(null);
  const session = useRef<SensorSession | null>(null);
  const slides = useRef<TakeResult['slide_events']>([]);
  const wakeLock = useRef<WakeLockSentinel | null>(null);
  const { apply, reset } = useSensors.getState();

  const release = useCallback(async () => {
    const s = session.current;
    session.current = null;
    void wakeLock.current?.release().catch(() => undefined);
    wakeLock.current = null;
    return s ? s.stop() : null;
  }, []);
  useEffect(() => () => void release(), [release]);

  const start = useCallback(async (record = false) => { // drills and practice only need the live readings
    setError(null);
    reset();
    slides.current = [{ index: 0, t: 0 }];
    setPhase('starting');
    const s = new SensorSession(apply, record);
    session.current = s;
    try {
      await s.start();
      // A phone that dims and locks would cut the recording.
      const lock = (await navigator.wakeLock?.request('screen').catch(() => null)) ?? null;
      if (session.current !== s) { // the page was left while the browser asked for the microphone
        void lock?.release();
        void s.stop();
        return false;
      }
      wakeLock.current = lock;
      setPhase('live');
      return true;
    } catch (e) {
      session.current = null;
      setError(errorText(e));
      setPhase('idle');
      return false;
    }
  }, [apply, reset]);

  const slide = useCallback((index: number) => {
    if (session.current) slides.current.push({ index, t: session.current.elapsed });
  }, []);

  const stop = useCallback(async (): Promise<TakeResult | null> => {
    const result = await release();
    setPhase('idle');
    return result && { ...result, slide_events: slides.current };
  }, [release]);

  return { phase, error, start, stop, slide, session };
}
