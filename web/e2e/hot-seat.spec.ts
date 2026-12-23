import path from 'node:path';
import { expect, test } from '@playwright/test';
import { E2E_DIR } from '../playwright.config';
import { unlock } from './helpers';

test('choose the questions and the time, answer out loud, and read the verdict', async ({ page }) => {
  await unlock(page, '/settings/apps');
  await page.getByLabel('What is it for?').fill('Hot seat coach');
  await page.getByRole('button', { name: 'Create token' }).click();
  const token = await page.getByText(/^pitch_mcp_/).innerText();
  const coach = async (name: string, args: object) => {
    const res = await page.request.post('/mcp', {
      headers: { Authorization: `Bearer ${token}`, Accept: 'application/json, text/event-stream' },
      data: { jsonrpc: '2.0', id: 1, method: 'tools/call', params: { name, arguments: args } },
    });
    const { result } = await res.json();
    expect(result.isError, result.content[0].text).toBeFalsy();
    return result.content[0].text as string;
  };

  await page.goto('/rehearse');
  await page.getByLabel('Name this take').fill('Hot seat pitch');
  await page.getByRole('button', { name: 'Start rehearsal' }).click();
  await expect(page.getByTestId('total-timer')).toContainText('0:03');
  await page.getByRole('button', { name: 'Stop' }).click();
  await expect(page.getByTestId('transcript')).toBeVisible();
  const takeId = page.url().split('/').pop()!;

  await page.goto(`/hot-seat?take=${takeId}`);
  await page.getByLabel('Questions').fill('11');
  await expect(page.getByRole('alert')).toContainText('1 to 10 questions');
  await page.getByLabel('Questions').fill('3');
  await page.getByLabel('Seconds per answer').fill('20');
  await expect(page.getByText(/“Hot seat pitch”.*3 questions, 20 seconds each/)).toBeVisible();
  await page.screenshot({ path: path.join(E2E_DIR, 'hotseat-setup.png') });

  // The coach writes the questions, and the open page shows them by itself.
  await coach('create_hot_seat', { pitch_id: takeId, seconds_per_answer: 20, questions: ['Who pays you today, and how much?', 'Why will Shopify not copy this next year?', 'What does the money buy?'] });
  await expect(page).toHaveURL(/\/hot-seat\/[\w-]+$/);
  const seatId = page.url().split('/').pop()!;
  await page.getByLabel('Questions').fill('2');
  await page.getByLabel('Seconds per answer').fill('15');
  await page.getByRole('button', { name: 'Ask me the first question' }).click();
  await expect(page.getByTestId('question')).toHaveText('Who pays you today, and how much?');
  await page.waitForTimeout(3000);
  await page.screenshot({ path: path.join(E2E_DIR, 'hotseat-live.png') });
  await page.getByRole('button', { name: 'Next question' }).click();
  await expect(page.getByTestId('question-counter')).toHaveText('Question 2 of 2');
  await expect(page.getByText('Time is up. Finish your sentence.')).toBeVisible(); // then it stops by itself
  await expect(page.getByTestId('answer')).toHaveCount(2);
  await expect(page.getByTestId('answer').first()).toContainText('Started after');

  expect(await coach('get_hot_seat', {})).toContain('time limit: 15 seconds');
  await coach('save_hot_seat_review', { hot_seat_id: seatId, review: { summary: 'Strong start, weak on competition.', answers: [
    { question_number: 1, verdict: 'answered', feedback: 'You named paying customers.' },
    { question_number: 2, verdict: 'dodged', feedback: 'You never said why Shopify would not copy you.', better_answer: 'Shopify earns from every label it sells. We make stores ship together, which cuts that income.' },
  ] } });
  await expect(page.getByTestId('hot-seat-review')).toContainText('weak on competition');
  await expect(page.getByTestId('answer').last()).toContainText('Not answered');
  await page.screenshot({ path: path.join(E2E_DIR, 'hotseat-results.png'), fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: path.join(E2E_DIR, 'hotseat-phone.png'), fullPage: true });

  await page.goto('/history');
  await expect(page.getByText('Hot seat pitch')).toHaveCount(1); // the answers are not a take
  page.on('dialog', d => d.accept());
  await page.goto(`/hot-seat/${seatId}`);
  await page.getByRole('button', { name: 'Delete this hot seat' }).click();
  await expect(page.getByTestId('hot-seats').getByText('Hot seat pitch')).toHaveCount(0);
});
