import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { ECSMemService } from './ecsmemService.js';
import { ECSMemChat } from './ecsmemChat.js';

const fact = (value, evidence) => ({ kind: 'fact', condition: { subject: 'user', attribute: 'birthday', scope: 'long_term' }, value, evidence, confidence: .9 });
function setup(t) {
  const dir = mkdtempSync(path.join(os.tmpdir(), 'ecsmem-chat-'));
  const memory = new ECSMemService(path.join(dir, 'chat.sqlite'));
  t.after(() => { memory.close(); rmSync(dir, { recursive: true, force: true }); });
  const calls = [];
  const model = { status: { ready: true, answerModel: 'test', extractorModel: 'test' }, facts: [],
    async complete(stage, messages, system) {
      calls.push({ stage, messages, system });
      return { text: stage === 'answer' ? 'Test answer' : JSON.stringify({ memory_facts: this.facts }), durationMs: 1, usage: {} };
    } };
  const chat = new ECSMemChat(memory, model);
  const { id } = chat.create('owner', '/project', 'Test chat');
  return { memory, chat, model, calls, id };
}
const send = (chat, id, request, text) => chat.send('owner', '/project', id, { request, text });
test('turns extract, normalize, persist and inject memory on subsequent queries', async t => {
  const { memory, chat, model, calls, id } = setup(t);
  model.facts = [fact('June 11', 'My birthday is June 11.')];
  const first = await send(chat, id, 'request-1', 'My birthday is June 11.');
  assert.equal(first.status, 'complete');
  const state = memory.read('owner', '/project', id).states[0].state;
  assert.equal(state.history[0].sourceTurnId, 'request-1:user');
  assert.equal(state.transitions[0].operation, 'create');
  model.facts = [];
  const second = await send(chat, id, 'request-2', "What is the user's birthday?");
  assert.equal(second.status, 'complete');
  assert.ok(second.trace.retrieved.length > 0);
  assert.match(calls.findLast(c => c.stage === 'answer').system, /June 11/);
  assert.equal(calls.length, 4);
});
test('duplicate requests do not call model twice and conversations are isolated', async t => {
  const { chat, calls, id } = setup(t);
  await send(chat, id, 'request-1', 'Hello');
  await send(chat, id, 'request-1', 'Hello');
  assert.equal(calls.length, 2);
  await assert.rejects(send(chat, id, 'request-1', 'Different'), e => e.status === 409);
  assert.throws(() => chat.turns('other', '/project', id), e => e.status === 404);
  assert.throws(() => chat.turns('owner', '/other', id), e => e.status === 404);
  const other = chat.create('owner', '/project', 'Another chat').id;
  assert.deepEqual(chat.turns('owner', '/project', other), []);
});
test('explicit corrections use the existing controller and keep history', async t => {
  const { memory, chat, model, id } = setup(t);
  model.facts = [fact('June 11', 'My birthday is June 11.')];
  await send(chat, id, 'request-1', 'My birthday is June 11.');
  model.facts = [fact('June 12', 'Correction: my birthday is June 12, not June 11.')];
  await send(chat, id, 'request-2', 'Correction: my birthday is June 12, not June 11.');
  const state = memory.read('owner', '/project', id).states[0].state;
  assert.equal(state.transitions.at(-1).operation, 'update');
  assert.match(state.value, /12/);
  assert.equal(state.history.length, 2);
});
test('manual edits survive new extraction and disabled records are not retrieved', async t => {
  const { memory, chat, model, calls, id } = setup(t);
  model.facts = [fact('June 11', 'My birthday is June 11.')];
  await send(chat, id, 'request-1', 'My birthday is June 11.');
  let row = memory.read('owner', '/project', id).states[0];
  memory.update('owner', '/project', id, row.id, { revision: row.revision, condition: row.state.condition, value: 'July 20', status: 'active', enabled: true, reason: 'Human correction' });
  model.facts = [];
  await send(chat, id, 'request-2', "What is the user's birthday?");
  const system = calls.findLast(c => c.stage === 'answer').system;
  assert.match(system, /July 20/);
  assert.doesNotMatch(system, /June 11/);
  model.facts = [fact('June 12', 'Correction: my birthday is June 12.')];
  await send(chat, id, 'request-3', 'Correction: my birthday is June 12.');
  row = memory.read('owner', '/project', id).states[0];
  assert.equal(row.state.value, 'July 20');
  memory.update('owner', '/project', id, row.id, { revision: row.revision, condition: row.state.condition, value: row.state.value, status: 'active', enabled: false, reason: 'Disable' });
  model.facts = [];
  const result = await send(chat, id, 'request-4', "What is the user's birthday?");
  assert.equal(result.trace.retrieved.length, 0);
});
test('unsupported evidence fails atomically and write retry does not regenerate answer', async t => {
  const { memory, chat, model, calls, id } = setup(t);
  model.facts = [fact('June 11', 'Invented quote')];
  const failed = await send(chat, id, 'request-1', 'My birthday is June 11.');
  assert.equal(failed.status, 'extraction_failed');
  assert.equal(memory.read('owner', '/project', id).states.length, 0);
  assert.ok(failed.answer);
  model.facts = [fact('June 11', 'My birthday is June 11.')];
  const retried = await chat.send('owner', '/project', id, { request: 'request-1' }, true);
  assert.equal(retried.status, 'complete');
  assert.equal(retried.trace.error, undefined);
  assert.equal(calls.filter(c => c.stage === 'answer').length, 1);
  assert.equal(memory.read('owner', '/project', id).states.length, 1);
});
test('only one writer runs per conversation', async t => {
  const { chat, model, id } = setup(t);
  const original = model.complete;
  let release;
  model.complete = async function(stage, ...args) {
    if (stage === 'answer') await new Promise(resolve => { release = resolve; });
    return original.call(this, stage, ...args);
  };
  const first = send(chat, id, 'request-1', 'Hello');
  try { await assert.rejects(send(chat, id, 'request-2', 'Second'), e => e.status === 409); }
  finally { release(); }
  assert.equal((await first).status, 'complete');
});
