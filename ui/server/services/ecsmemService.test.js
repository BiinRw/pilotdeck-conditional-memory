import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync, readFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { ECSMemService } from './ecsmemService.js';
import { createStructuredStateKey } from '../../../src/context/memory/structuredFacts/index.ts';

const example = () => ({ name: 'Test', dataset: 'Controlled', snapshot: {
  sessionId: 's1', facts: [{ factId: 'f1', evidence: 'Be concise for code.' }],
  states: [{
    stateKey: 'user|answer_style|long_term|code', kind: 'preference', status: 'active',
    condition: { subject: 'user', attribute: 'answer_style', scope: 'long_term', context: 'code' },
    value: 'concise', canonicalValue: 'concise', confidence: .9, evidenceCount: 1,
    sourceFactIds: ['f1'], history: [{ value: 'concise', canonicalValue: 'concise', evidence: 'Be concise for code.', sourceTurnId: 'turn1' }],
  }],
} });
function setup(t) {
  const dir = mkdtempSync(path.join(os.tmpdir(), 'ecsmem-test-'));
  const service = new ECSMemService(path.join(dir, 'memory.sqlite'));
  t.after(() => { service.close(); rmSync(dir, { recursive: true, force: true }); });
  return { service, filename: path.join(dir, 'memory.sqlite') };
}
function patch(row, extra = {}) {
  return { revision: row.revision, value: row.state.value, condition: row.state.condition,
    status: row.state.status, enabled: row.enabled, reason: 'Human correction', ...extra };
}
test('import is idempotent, isolated, and preserves original evidence', t => {
  const { service } = setup(t);
  const { id } = service.import('u', '/p', example());
  assert.equal(service.import('u', '/p', example()).id, id);
  assert.equal(service.list('u', '/p').length, 1);
  assert.equal(service.list('other', '/p').length, 0);
  assert.throws(() => service.read('other', '/p', id), e => e.status === 404);
  assert.throws(() => service.read('u', '/other', id), e => e.status === 404);
  const result = service.read('u', '/p', id);
  assert.equal(result.states[0].state.linkedFacts[0].evidence, 'Be concise for code.');
  assert.equal(result.profiles.length, 1);
});
test('corrections are persisted, audited, and use optimistic locking', t => {
  const { service, filename } = setup(t);
  const { id } = service.import('u', '/p', example());
  const row = service.read('u', '/p', id).states[0];
  service.update('u', '/p', id, row.id, patch(row, { value: 'detailed', status: 'conflicted' }));
  assert.throws(() => service.update('u', '/p', id, row.id, patch(row)), e => e.status === 409);
  const audit = service.audit('u', '/p', id, row.id);
  assert.equal(audit.length, 1);
  assert.equal(audit[0].before.state.value, 'concise');
  assert.equal(audit[0].after.state.value, 'detailed');
  assert.deepEqual(audit[0].before.state.history, audit[0].after.state.history);
  assert.equal(service.read('u', '/p', id).profiles.length, 0);
  const reopened = new ECSMemService(filename);
  assert.equal(reopened.read('u', '/p', id).states[0].state.value, 'detailed');
  reopened.close();
  assert.equal(service.import('u', '/p', example()).duplicate, true);
  assert.equal(service.read('u', '/p', id).states[0].state.value, 'detailed');
});
test('disabled records stay stored but are excluded from profiles', t => {
  const { service } = setup(t);
  const { id } = service.import('u', '/p', example());
  const row = service.read('u', '/p', id).states[0];
  service.update('u', '/p', id, row.id, patch(row, { enabled: false }));
  const data = service.read('u', '/p', id);
  assert.equal(data.states.length, 1);
  assert.equal(data.profiles.length, 0);
});
test('malformed imports and updates fail without partial writes', t => {
  const { service } = setup(t);
  assert.throws(() => service.import('u', '/p', null), e => e.status === 400);
  const broken = example();
  broken.snapshot.states.push({ ...broken.snapshot.states[0], stateKey: 'second', history: [null] });
  assert.throws(() => service.import('u', '/p', broken), e => e.status === 400);
  assert.equal(service.list('u', '/p').length, 0);
  const { id } = service.import('u', '/p', example());
  const row = service.read('u', '/p', id).states[0];
  assert.throws(() => service.update('u', '/p', id, row.id, patch(row, { reason: '' })), e => e.status === 400);
  assert.equal(service.audit('u', '/p', id, row.id).length, 0);
});
test('all three frozen datasets import and derive entity profiles', t => {
  const { service } = setup(t);
  const examples = JSON.parse(readFileSync(new URL('../data/ecsmem/examples.json', import.meta.url), 'utf8'));
  assert.equal(examples.length, 3);
  for (const input of examples) {
    const { id } = service.import('u', '/p', input);
    const data = service.read('u', '/p', id);
    assert.equal(data.states.length, input.snapshot.states.length);
    assert.ok(data.profiles.length > 0, input.dataset);
    assert.deepEqual(data.states.map(x => x.state.stateKey), input.snapshot.states.map(x => x.stateKey));
  }
});
test('changing conditions rejects duplicate identity and preserves both states', t => {
  const { service } = setup(t);
  const data = example();
  const second = structuredClone(data.snapshot.states[0]);
  second.condition.context = 'travel';
  second.stateKey = createStructuredStateKey(second.condition);
  data.snapshot.states.push(second);
  const { id } = service.import('u', '/p', data);
  const row = service.read('u', '/p', id).states[0];
  assert.throws(() => service.update('u', '/p', id, row.id, patch(row, { condition: second.condition })), e => e.status === 409);
  assert.equal(service.read('u', '/p', id).states.length, 2);
  assert.equal(service.audit('u', '/p', id, row.id).length, 0);
});
test('snapshot round trip preserves enabled flags and source facts', t => {
  const { service } = setup(t);
  const { id } = service.import('u', '/p', example());
  const row = service.read('u', '/p', id).states[0];
  service.update('u', '/p', id, row.id, patch(row, { enabled: false }));
  const data = service.read('u', '/p', id);
  const exported = { name: 'Exported', dataset: 'Controlled', snapshot: { sessionId: 's1',
    states: data.states.map(r => ({ ...r.state, managerEnabled: r.enabled })),
    facts: data.states.flatMap(r => r.state.linkedFacts),
  } };
  const next = service.import('u', '/other', exported);
  const restored = service.read('u', '/other', next.id);
  assert.equal(restored.states[0].enabled, false);
  assert.deepEqual(restored.states[0].state.history, row.state.history);
  assert.deepEqual(restored.states[0].state.linkedFacts, row.state.linkedFacts);
});
