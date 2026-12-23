import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
import { defineConfig } from '@playwright/test';

export const E2E_PORT = Number(process.env.E2E_PORT || 8765);
export const E2E_DIR = path.resolve(HERE, 'test-results', 'e2e-runtime');

/** Chrome hears the synthetic speaker prepared by global-setup. */
const chromeArgs = [
  '--use-fake-ui-for-media-stream',
  '--use-fake-device-for-media-stream',
  `--use-file-for-fake-audio-capture=${path.join(E2E_DIR, 'voice.wav')}`,
];

export default defineConfig({
  testDir: './e2e',
  timeout: 180_000,
  expect: { timeout: 60_000 },
  // Tests share the one owner but never each other's decks and takes, so they can run side by side.
  fullyParallel: true,
  workers: process.env.CI ? 1 : 4,
  reporter: [['list']],
  projects: [
    { name: 'setup', testMatch: 'owner.setup.ts' }, // claims the install, so it goes first
    { name: 'app', testMatch: '*.spec.ts', dependencies: ['setup'] },
  ],
  globalSetup: './e2e/global-setup.ts',
  globalTeardown: './e2e/global-teardown.ts',
  use: {
    baseURL: `http://localhost:${E2E_PORT}`,
    channel: 'chrome',
    headless: true,
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
    permissions: ['microphone'],
    launchOptions: { args: chromeArgs },
  },
});
