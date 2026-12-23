import { act, createElement } from 'react';
import { createRoot } from 'react-dom/client';
import { expect, test, vi } from 'vitest';
import { startPcmRecorder } from '@/audio/pcmRecorder';
import { useTake } from './useTake';

vi.mock('@/audio/pcmRecorder', () => ({ PCM_SAMPLE_RATE: 16000, startPcmRecorder: vi.fn() }));

test('leaving the page while the browser asks for the microphone turns it off once allowed', async () => {
  (globalThis as any).IS_REACT_ACT_ENVIRONMENT = true;
  const stop = vi.fn(async () => null);
  let allow!: () => void;
  vi.mocked(startPcmRecorder).mockReturnValue(new Promise(r => (allow = () => r({ stop }))));
  let take!: ReturnType<typeof useTake>;
  const root = createRoot(document.createElement('div'));
  act(() => root.render(createElement(() => { take = useTake(); return null; })));
  let started!: Promise<boolean>;
  act(() => { started = take.start(true); });
  act(() => root.unmount());
  allow();
  expect(await started).toBe(false);
  expect(stop).toHaveBeenCalledOnce();
});
