import path from 'node:path';
import { expect, test } from '@playwright/test';
import { E2E_DIR } from '../playwright.config';
import { unlock, writeDeck } from './helpers';

test('pitch a deck slide by slide, read the report, print it, find it in Coach', async ({ page }) => {
  await unlock(page);
  await writeDeck(page, 'Studio deck');
  await page.getByRole('button', { name: 'Rehearse this deck' }).click();
  await page.getByLabel('Name this take').fill('Run one');
  await page.getByRole('button', { name: 'Start rehearsal' }).click();

  const counter = page.getByTestId('slide-counter');
  await expect(counter).toHaveText('Slide 1 of 3');
  await expect(page.getByTestId('hud-voice')).toContainText(/Lively|Flat/);
  await page.keyboard.press('ArrowRight');
  await expect(counter).toHaveText('Slide 2 of 3');
  await page.waitForTimeout(5000);
  await page.keyboard.press('Space');
  await expect(counter).toHaveText('Slide 3 of 3');
  await page.waitForTimeout(5000);
  await page.screenshot({ path: path.join(E2E_DIR, 'presenter.png') });
  await page.getByRole('button', { name: 'Stop' }).click();

  await expect(page).toHaveURL(/\/report\/[\w-]+$/);
  await expect(page.getByTestId('slide-row')).toHaveCount(3);
  await expect(page.getByTestId('transcript')).toContainText('retailers');
  await expect(page.locator('.filler', { hasText: 'um,' }).first()).toBeVisible();
  await expect(page.getByTestId('score-vocal_variety')).toBeVisible();
  await expect(page.getByTestId('ask-coach')).toContainText('Run one');
  await page.getByRole('button', { name: 'Play this slide' }).last().click();
  await expect.poll(() => page.locator('audio').evaluate(a => (a as HTMLAudioElement).currentTime)).toBeGreaterThan(3);
  await page.screenshot({ path: path.join(E2E_DIR, 'report.png'), fullPage: true });

  await page.getByRole('link', { name: 'Print or PDF' }).click();
  await expect(page.getByTestId('print')).toBeVisible();
  await expect(page.getByTestId('transcript')).toContainText('retailers');
  const pdf = await page.pdf({ path: path.join(E2E_DIR, 'report.pdf') });
  expect(pdf.length).toBeGreaterThan(20_000);

  await page.goto('/coach');
  await expect(page.getByTestId('transcript')).toContainText('retailers');
});

test('a take that cannot be sent is kept in the page and can be sent again', async ({ page }) => {
  await unlock(page, '/rehearse');
  await page.route('**/api/rehearsals', r => r.abort());
  await page.getByRole('button', { name: 'Start rehearsal' }).click();
  await expect(page.getByTestId('total-timer')).toContainText('0:04');
  await page.getByRole('button', { name: 'Stop' }).click();
  await expect(page.getByRole('alert')).toContainText('was not sent');
  await expect(page.getByRole('link', { name: 'Save the recording' })).toHaveAttribute('href', /^blob:/);

  await page.unroute('**/api/rehearsals');
  await page.getByRole('button', { name: 'Send again' }).click();
  await expect(page.getByTestId('transcript')).toContainText('retailers');
});

test('two takes can be compared and a goal is checked against the last one', async ({ page }) => {
  await unlock(page);
  for (const [title, seconds] of [['First try', '0:03'], ['Second try', '0:05']]) {
    await page.goto('/rehearse');
    await page.getByLabel('Name this take').fill(title);
    await page.getByRole('button', { name: 'Start rehearsal' }).click();
    await expect(page.getByTestId('total-timer')).toContainText(seconds);
    await page.getByRole('button', { name: 'Stop' }).click();
    await expect(page.getByTestId('transcript')).toBeVisible();
  }
  await page.goto('/history');
  await page.getByLabel('Compare First try').check();
  await page.getByLabel('Compare Second try').check();
  await page.getByRole('button', { name: /^Compare/ }).click();
  await expect(page.getByLabel('Then')).toContainText('First try');
  await expect(page.getByTestId('compare-notes')).toBeVisible();

  await page.goto('/history');
  await page.getByRole('button', { name: 'Add a goal' }).click();
  await page.getByRole('button', { name: 'Save goal' }).click();
  await expect(page.getByTestId('goals')).toContainText('in your last take');
});
