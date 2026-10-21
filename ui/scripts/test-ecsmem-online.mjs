// Explicit opt-in: two synthetic turns, four live model requests at most (excluding provider retries).
import { mkdtempSync, rmSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { ECSMemService } from '../server/services/ecsmemService.js';
import { ECSMemChat } from '../server/services/ecsmemChat.js';
if (process.env.ECSMEM_REAL_SMOKE !== '1') throw new Error('Set ECSMEM_REAL_SMOKE=1 to allow live model calls');
const directory = mkdtempSync(path.join(os.tmpdir(), 'ecsmem-live-'));
const memory = new ECSMemService(path.join(directory, 'test.sqlite'));
try {
  const chat = new ECSMemChat(memory);
  console.log('Models:', chat.model.status);
  const { id } = chat.create('smoke', '/synthetic', 'Synthetic integration check');
  for (const [request, text] of [['smoke-turn-1', 'My birthday is June 11.'], ['smoke-turn-2', "What is the user's birthday?"]]) {
    const result = await chat.send('smoke', '/synthetic', id, { request, text });
    console.log(JSON.stringify({ request, status: result.status, answer: result.answer, facts: result.trace.factsWritten,
      retrieved: result.trace.retrieved?.length, plan: result.trace.plan?.operation,
      answerMs: result.trace.answerMs, extractMs: result.trace.extractMs, error: result.trace.error }));
    if (result.status !== 'complete') throw new Error('Live smoke did not complete');
    if (request === 'smoke-turn-2' && !result.trace.retrieved?.length) throw new Error('No retrieved state on second turn');
  }
  console.log('PASS: live answer -> extraction -> SQLite -> retrieval -> next answer');
} finally { memory.close(); rmSync(directory, { recursive: true, force: true }); }
