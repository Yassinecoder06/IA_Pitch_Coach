import { expect, test } from '@playwright/test';
import { unlock } from './helpers';

test('the theme choice survives a reload', async ({ page }) => {
  await unlock(page, '/settings/appearance');
  await page.getByRole('radio', { name: 'Dark' }).click();
  await page.reload();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
});

const fades = () => document.getAnimations().filter(a => (a.effect as KeyframeEffect).pseudoElement?.startsWith('::view-transition')).length;

test('switching theme cross-fades, and two quick switches end on the last one', async ({ page }) => {
  await unlock(page, '/settings/appearance');
  await page.getByRole('radio', { name: 'Dark' }).click();
  await expect.poll(() => page.evaluate(fades), { intervals: [20] }).toBeGreaterThan(0);
  await page.getByRole('radio', { name: 'Light' }).click();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light');
  await expect.poll(() => page.evaluate(fades)).toBe(0);
});

test('with reduced motion the theme switches at once', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await unlock(page, '/settings/appearance');
  await page.getByRole('radio', { name: 'Dark' }).click();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
  expect(await page.evaluate(fades)).toBe(0);
});
