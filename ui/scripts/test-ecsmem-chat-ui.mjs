import { chromium, expect } from '@playwright/test';
import express from 'express';
import { createServer } from 'vite';
import react from '@vitejs/plugin-react';
import { mkdtempSync, rmSync, mkdirSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ECSMemService } from '../server/services/ecsmemService.js';
import { createECSMemRouter } from '../server/routes/ecsmem.js';
const directory = mkdtempSync(path.join(os.tmpdir(), 'ecsmem-chat-ui-'));
const memory = new ECSMemService(path.join(directory, 'test.sqlite'));
const model = { status: { ready: true, answerModel: 'test-fixture', extractorModel: 'test-fixture', endpoint: 'local test' },
  async complete(stage, messages, system) {
    if (stage === 'answer') return { text: system.includes('June 12') ? 'June 12' : 'Got it.', durationMs: 1 };
    const current = JSON.parse(messages[0].content).current.user;
    return { text: JSON.stringify({ memory_facts: current === 'My birthday is June 11.' ? [{ kind: 'fact',
      condition: { subject: 'user', attribute: 'birthday', scope: 'long_term' }, value: 'June 11', evidence: current, confidence: .9 }] : [] }), durationMs: 1 };
  },
};
const app = express();
app.use(express.json());
app.use('/api/ecsmem', (req,_res,next) => { req.user = { id: 'ui-test' }; next(); }, createECSMemRouter(memory, model));
const vite = await createServer({ root: fileURLToPath(new URL('../', import.meta.url)), configFile: false,
  plugins: [react()], server: { middlewareMode: true, hmr: false } });
app.use(vite.middlewares);
const server = await new Promise(resolve => { const s = app.listen(0, '127.0.0.1', () => resolve(s)); });
let browser;
try {
  browser = await chromium.launch({ headless: true, executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
  const errors = []; page.on('pageerror', e => errors.push(e.message));
  await page.goto(`http://127.0.0.1:${server.address().port}/ecsmem-demo.html`);
  await page.getByRole('button', { name: '新对话', exact: true }).click();
  await expect(page.getByLabel('对话消息')).toBeEnabled();
  await page.getByLabel('对话消息').fill('My birthday is June 11.');
  await page.getByRole('button', { name: '发送消息' }).click();
  await expect(page.getByText('已写入 1 条事实', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: '条件记忆', exact: true }).click();
  await expect(page.locator('.em-state-row')).toHaveCount(1);
  await page.getByRole('button', { name: '修改记忆', exact: true }).click();
  await page.locator('[name=value]').fill('June 12');
  await page.locator('[name=reason]').fill('Test human correction');
  await page.getByRole('button', { name: '保存修改' }).click();
  await expect(page.locator('.em-current-value')).toHaveText('June 12');
  await page.getByRole('button', { name: '在线对话', exact: true }).click();
  await page.getByLabel('对话消息').fill("What is the user's birthday?");
  await page.getByRole('button', { name: '发送消息' }).click();
  await expect(page.locator('.em-chat-message.assistant').last()).toHaveText('June 12');
  await expect(page.locator('.em-chat-turn-meta').last()).toContainText('已写入 0 条事实');
  await page.locator('.em-chat-trace').last().locator('summary').click();
  await expect(page.locator('.em-chat-trace').last().locator('pre')).toContainText('June 12');
  const sharing = page.getByRole('checkbox', { name: '跨对话共享长期记忆（同用户、同项目）' });
  await sharing.check();
  await expect(sharing).toBeEnabled();
  await page.getByRole('button', { name: '新对话', exact: true }).click();
  await expect(page.getByLabel('对话消息')).toBeEnabled();
  await expect(sharing).not.toBeChecked();
  await sharing.check();
  await expect(sharing).toBeEnabled();
  await page.getByLabel('对话消息').fill("What is the user's birthday?");
  await page.getByRole('button', { name: '发送消息' }).click();
  await expect(page.locator('.em-chat-message.assistant').last()).toHaveText('June 12');
  await page.locator('.em-chat-trace').last().locator('summary').first().click();
  await expect(page.locator('.em-chat-trace').last()).toContainText('共享来源');
  mkdirSync('/tmp/ecsmem-online-ui', { recursive: true });
  await page.screenshot({ path: '/tmp/ecsmem-online-ui/desktop.png' });
  await page.reload();
  await page.locator('.em-collections button').first().click();
  await expect(page.locator('.em-chat-turn')).toHaveCount(1);
  await expect(sharing).toBeChecked();
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: '/tmp/ecsmem-online-ui/mobile.png' });
  if (await page.evaluate(() => document.documentElement.scrollWidth > innerWidth)) throw new Error('Horizontal overflow');
  if (errors.length) throw new Error(errors.join('\n'));
  console.log('PASS: UI creation, message, write, manual correction, next-answer injection, reload, desktop/mobile (mock model)');
} finally {
  await browser?.close(); await vite.close(); server.closeAllConnections();
  await new Promise(resolve => server.close(resolve)); memory.close(); rmSync(directory, { recursive: true, force: true });
}
