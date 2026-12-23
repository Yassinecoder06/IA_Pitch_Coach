import { expect, test } from '@playwright/test';
import { unlock } from './helpers';

test('the theme choice survives a reload', async ({ page }) => {
  await unlock(page, '/settings/appearance');
  await page.getByRole('radio', { name: 'Light' }).click();
  await page.reload();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light');
});
