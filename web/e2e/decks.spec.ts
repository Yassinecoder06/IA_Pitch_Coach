import path from 'node:path';
import { expect, test } from '@playwright/test';
import { E2E_DIR } from '../playwright.config';
import { unlock, writeDeck } from './helpers';

test('write an outline, edit what to say, save, and find it again', async ({ page }) => {
  await unlock(page);
  await writeDeck(page, 'Outline deck');
  const slides = page.getByLabel('Slides');
  await slides.getByText('2. FreightPilot pools the volume').click();
  await page.getByLabel(/Speaker notes/).fill('Say the saving per parcel.');
  await page.getByRole('button', { name: 'Save changes' }).click();
  await expect(page.getByText('Deck saved.')).toBeVisible();
  await page.reload();
  await slides.getByText('2. FreightPilot pools the volume').click();
  await expect(page.getByLabel(/Speaker notes/)).toHaveValue('Say the saving per parcel.');
});

for (const file of ['sample.pdf', 'sample.pptx']) {
  test(`upload ${file}: every page becomes a slide`, async ({ page }) => {
    await unlock(page, '/decks');
    await page.getByTestId('deck-file').setInputFiles(path.join(E2E_DIR, file));
    await expect(page).toHaveURL(/\/decks\/[\w-]+$/, { timeout: 120_000 });
    const thumbs = page.getByLabel('Slides').locator('img');
    await expect(thumbs).toHaveCount(3);
    await expect.poll(() => thumbs.first().evaluate(img => (img as HTMLImageElement).naturalWidth)).toBeGreaterThan(1000);
    await expect(page.getByLabel('Slides')).toContainText('Shipping eats retail margins');
    // Speaker notes come from the PPTX itself.
    if (file.endsWith('pptx')) await expect(page.getByLabel(/Speaker notes/)).toHaveValue("Open with a store owner's story.");
  });
}
