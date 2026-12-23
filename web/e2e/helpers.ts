import { expect, type Page } from '@playwright/test';

export const PASSPHRASE = 'correct horse battery';

/** Unlocks this browser. owner.setup.ts chose the passphrase. */
export async function unlock(page: Page, path = '/coach') {
  const res = await page.request.post('/api/auth/unlock', { data: { passphrase: PASSPHRASE } });
  expect(res.ok()).toBeTruthy();
  await page.goto(path);
}

export async function writeDeck(page: Page, title: string) {
  await page.goto('/decks');
  await page.getByRole('button', { name: 'Write an outline' }).click();
  await page.getByLabel('Deck title').fill(title);
  await page.getByRole('button', { name: 'Create 3 slides' }).click();
  await expect(page).toHaveURL(/\/decks\/[\w-]+$/);
}
