import { createHash } from 'node:crypto';
import { expect, test } from '@playwright/test';
import { PASSPHRASE, unlock } from './helpers';

const CALLBACK = 'http://localhost:9/callback';
const VERIFIER = 'v'.repeat(60);

test('a chat app asks to connect, the owner unlocks and allows it, then disconnects it', async ({ page }) => {
  const app = await (
    await page.request.post('/register', {
      data: { client_name: 'Claude', redirect_uris: [CALLBACK], token_endpoint_auth_method: 'none', grant_types: ['authorization_code', 'refresh_token'], response_types: ['code'] },
    })
  ).json();
  await page.route(`${CALLBACK}*`, r => r.fulfill({ body: 'back in the chat app' }));
  await page.goto(
    `/authorize?${new URLSearchParams({
      client_id: app.client_id, redirect_uri: CALLBACK, response_type: 'code', state: 's1', scope: 'pitch',
      code_challenge: createHash('sha256').update(VERIFIER).digest('base64url'), code_challenge_method: 'S256',
    })}`,
  );
  await page.getByLabel('Passphrase', { exact: true }).fill(PASSPHRASE);
  await page.getByRole('button', { name: 'Unlock' }).click();
  await expect(page.getByRole('heading', { name: 'Let Claude coach you?' })).toBeVisible();
  await page.getByRole('button', { name: 'Allow Claude' }).click();
  await page.waitForURL(/localhost:9\/callback/);

  const code = new URL(page.url()).searchParams.get('code')!;
  const token = await page.request.post('/token', {
    form: { client_id: app.client_id, grant_type: 'authorization_code', code, redirect_uri: CALLBACK, code_verifier: VERIFIER },
  });
  expect(token.ok()).toBeTruthy();

  await page.goto('/settings/apps');
  await expect(page.getByTestId('connected-apps')).toContainText('Claude');
  page.on('dialog', d => d.accept());
  await page.getByRole('button', { name: 'Disconnect Claude' }).click();
  await expect(page.getByRole('button', { name: 'Disconnect Claude' })).toHaveCount(0);
});

test('an access token made here opens the MCP server, until it is disconnected', async ({ page }) => {
  await unlock(page, '/settings/apps');
  await page.getByLabel('What is it for?').fill('My script');
  await page.getByRole('button', { name: 'Create token' }).click();
  const token = await page.getByText(/^pitch_mcp_/).innerText();
  const open = () =>
    page.request.post('/mcp', {
      headers: { Authorization: `Bearer ${token}`, Accept: 'application/json, text/event-stream' },
      data: { jsonrpc: '2.0', id: 1, method: 'initialize', params: { protocolVersion: '2025-06-18', capabilities: {}, clientInfo: { name: 'e2e', version: '1' } } },
    });
  expect((await open()).status()).toBe(200);
  page.on('dialog', d => d.accept());
  await page.getByRole('button', { name: 'Disconnect My script' }).click();
  await expect(page.getByRole('button', { name: 'Disconnect My script' })).toHaveCount(0);
  expect((await open()).status()).toBe(401);
});
