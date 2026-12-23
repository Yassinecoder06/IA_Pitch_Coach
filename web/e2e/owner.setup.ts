import fs from 'node:fs';
import path from 'node:path';
import { expect, test, type Page } from '@playwright/test';
import { E2E_DIR } from '../playwright.config';
import { PASSPHRASE } from './helpers';

/** The last code in the server log, as the owner would read it. */
const setupCode = () => fs.readFileSync(path.join(E2E_DIR, 'server.log'), 'utf8').match(/setup code: (\S+)/g)!.at(-1)!.split(' ').at(-1)!;

async function choose(page: Page, code: string, passphrase: string, again = passphrase) {
  await page.getByLabel('Setup code').fill(code);
  await page.getByLabel('New passphrase', { exact: true }).fill(passphrase);
  await page.getByLabel('Type it again').fill(again);
  await page.getByRole('button', { name: 'Save passphrase' }).click();
}

test('claim the install with the code from the log, lock it, unlock it, reset a forgotten passphrase', async ({ page }) => {
  await page.goto('/history'); // any address leads to the setup page
  await expect(page.getByRole('heading', { name: 'Set up your Pitch Coach' })).toBeVisible();
  await page.screenshot({ path: path.join(E2E_DIR, 'setup.png') });
  await choose(page, setupCode(), 'my first passphrase', 'my first passfrase');
  await expect(page.getByRole('alert')).toContainText('different');
  await choose(page, 'AAAA-AAAA', 'my first passphrase');
  await expect(page.getByRole('alert')).toContainText('code is not correct');
  await choose(page, setupCode(), 'my first passphrase');
  await expect(page.getByRole('heading', { name: 'No takes yet' })).toBeVisible();

  await page.getByRole('link', { name: 'Settings' }).click();
  await page.getByRole('button', { name: 'Lock' }).click();
  await page.getByLabel('Passphrase', { exact: true }).fill('wrong');
  await page.getByRole('button', { name: 'Unlock' }).click();
  await expect(page.getByRole('alert')).toContainText('not correct');
  await page.screenshot({ path: path.join(E2E_DIR, 'unlock.png') });

  await page.getByRole('button', { name: 'Forgot your passphrase?' }).click();
  await choose(page, setupCode(), 'my second passphrase');
  await expect(page.getByRole('heading', { name: 'Settings' })).toBeVisible();

  await page.getByRole('link', { name: 'Passphrase' }).click();
  await page.getByLabel('Current passphrase').fill('my second passphrase');
  await page.getByLabel(/^New passphrase/).fill(PASSPHRASE);
  await page.getByRole('button', { name: 'Change passphrase' }).click();
  await expect(page.getByText('Passphrase changed.')).toBeVisible();
  await page.getByRole('button', { name: 'Lock' }).click();
  await page.getByLabel('Passphrase', { exact: true }).fill(PASSPHRASE);
  await page.getByRole('button', { name: 'Unlock' }).click();
  await expect(page.getByRole('heading', { name: 'Settings' })).toBeVisible();
});
