import path from 'node:path';
import { expect, test } from '@playwright/test';
import { E2E_DIR } from '../playwright.config';
import { unlock } from './helpers';

test('practice reads the voice live and sums it up', async ({ page }) => {
  await unlock(page, '/practice');
  await page.getByRole('button', { name: 'Start practice' }).click();
  await expect(page.getByTestId('hud-voice')).toContainText(/Lively|Flat/);
  await expect(page.getByTestId('hud-pauses')).toContainText(/[1-9]/);
  await page.screenshot({ path: path.join(E2E_DIR, 'practice.png') });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: path.join(E2E_DIR, 'practice-phone.png') });
  await page.getByRole('button', { name: 'Stop', exact: true }).click();
  await expect(page.getByTestId('practice-summary')).toContainText(/You practised for 0:\d+ with [1-9]\d* pause/);
});

test('Pitch Surfer: a lively voice scores, and the run counts for the streak', async ({ page }) => {
  await unlock(page, '/arcade/pitch_surfer');
  await page.getByRole('radio', { name: 'Easy' }).click();
  await page.getByRole('button', { name: 'Play', exact: true }).click();
  await expect(page.getByTestId('game-over')).toContainText('Play again', { timeout: 90_000 });
  expect(Number(await page.getByTestId('final-score').innerText())).toBeGreaterThan(0);

  await page.goto('/arcade');
  await expect(page.getByTestId('streak')).toContainText('1 day in a row');
  await expect(page.getByText(/Best \d+/)).toBeVisible();
  await page.screenshot({ path: path.join(E2E_DIR, 'arcade.png') });
});
