import { DatabaseSync } from 'node:sqlite';
import { createHash, randomUUID } from 'node:crypto';
import { mkdirSync, chmodSync } from 'node:fs';
import path from 'node:path';
import { buildStructuredEntityProfiles, createStructuredStateKey } from '../../../src/context/memory/structuredFacts/index.ts';

export class MemoryInputError extends Error {
  constructor(message, status = 400) { super(message); this.status = status; }
}
const kinds = ['preference', 'fact', 'constraint', 'goal'];
const scopes = ['long_term', 'session', 'task_local'];
const statuses = ['active', 'pending', 'conflicted'];
function text(value, field, max = 2000, optional = false) {
  if (optional && (value === undefined || value === '')) return '';
  if (typeof value !== 'string' || !value.trim() || value.length > max) {
    throw new MemoryInputError(`Invalid ${field}`);
  }
  return value.trim();
}
function condition(c) {
  if (!c || !scopes.includes(c.scope)) throw new MemoryInputError('Invalid scope');
  if (c.attribute === 'prototype' || Object.hasOwn(Object.prototype, c.attribute)) {
    throw new MemoryInputError('Reserved attribute');
  }
  return { subject: text(c.subject, 'subject', 200), attribute: text(c.attribute, 'attribute', 200),
    scope: c.scope, ...(c.context ? { context: text(c.context, 'context', 2000) } : {}) };
}
export class ECSMemService {
  constructor(filename) {
    mkdirSync(path.dirname(filename), { recursive: true, mode: 0o700 });
    this.db = new DatabaseSync(filename);
    chmodSync(filename, 0o600);
    this.db.exec(`PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON; PRAGMA busy_timeout=5000;
      CREATE TABLE IF NOT EXISTS collections(
        id TEXT PRIMARY KEY, owner TEXT NOT NULL, project TEXT NOT NULL, name TEXT NOT NULL,
        dataset TEXT NOT NULL, session TEXT NOT NULL, source TEXT NOT NULL, fingerprint TEXT NOT NULL,
        created TEXT NOT NULL, UNIQUE(owner,project,fingerprint));
      CREATE TABLE IF NOT EXISTS states(
        id TEXT PRIMARY KEY, collection TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
        state_key TEXT NOT NULL, body TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 1,
        enabled INTEGER NOT NULL DEFAULT 1, UNIQUE(collection,state_key));
      CREATE TABLE IF NOT EXISTS audits(
        id INTEGER PRIMARY KEY, state TEXT NOT NULL REFERENCES states(id) ON DELETE CASCADE,
        actor TEXT NOT NULL, reason TEXT NOT NULL, before_json TEXT NOT NULL, after_json TEXT NOT NULL,
        created TEXT NOT NULL);
      CREATE INDEX IF NOT EXISTS states_collection ON states(collection);`);
  }
  close() { this.db.close(); }
  transaction(fn) {
    this.db.exec('BEGIN IMMEDIATE');
    try { const result = fn(); this.db.exec('COMMIT'); return result; }
    catch (error) { this.db.exec('ROLLBACK'); throw error; }
  }
  collection(owner, project, id) {
    const row = this.db.prepare('SELECT * FROM collections WHERE id=? AND owner=? AND project=?').get(id, owner, project);
    if (!row) throw new MemoryInputError('Collection not found', 404);
    return row;
  }
  list(owner, project) {
    return this.db.prepare(`SELECT c.*, COUNT(s.id) AS count FROM collections c LEFT JOIN states s ON s.collection=c.id
      WHERE c.owner=? AND c.project=? GROUP BY c.id ORDER BY c.created DESC`).all(owner, project);
  }
  import(owner, project, input) {
    if (!input || typeof input !== 'object') throw new MemoryInputError('Expected snapshot object');
    const name = text(input.name, 'name', 200);
    const dataset = text(input.dataset, 'dataset', 100);
    const snapshot = input.snapshot;
    if (!snapshot || !Array.isArray(snapshot.states) || !snapshot.states.length || snapshot.states.length > 5000) {
      throw new MemoryInputError('Expected snapshot.states (1–5000 records)');
    }
    if (snapshot.facts !== undefined && (!Array.isArray(snapshot.facts) || snapshot.facts.length > 50000)) {
      throw new MemoryInputError('Invalid snapshot.facts');
    }
    const facts = new Map((snapshot.facts || []).map(f => {
      if (!f || typeof f.factId !== 'string') throw new MemoryInputError('Invalid factId');
      return [f.factId, f];
    }));
    const keys = new Set();
    const states = snapshot.states.map(raw => {
      if (!raw || typeof raw !== 'object') throw new MemoryInputError('Invalid state record');
      const c = condition(raw.condition);
      if (!kinds.includes(raw.kind) || !statuses.includes(raw.status)) throw new MemoryInputError('Invalid kind/status');
      const value = text(raw.value, 'value', 20000);
      for (const field of ['history', 'transitions', 'previousValues', 'exceptions']) {
        if (raw[field] !== undefined && (!Array.isArray(raw[field]) ||
            raw[field].some(item => !item || typeof item !== 'object'))) {
          throw new MemoryInputError(`Invalid ${field}`);
        }
      }
      for (const item of raw.history || []) {
        for (const field of ['value', 'canonicalValue', 'evidence', 'sourceTurnId']) {
          if (item[field] !== undefined && typeof item[field] !== 'string') throw new MemoryInputError(`Invalid history.${field}`);
        }
      }
      // Archived event identities can include an event discriminator. Do not collapse them on import.
      const key = text(raw.stateKey || createStructuredStateKey(c), 'stateKey', 3000);
      if (keys.has(key)) throw new MemoryInputError('Duplicate normalized state identity');
      keys.add(key);
      return { ...raw, condition: c, value, stateKey: key,
        canonicalValue: typeof raw.canonicalValue === 'string' ? raw.canonicalValue : value.normalize('NFKC').toLowerCase(),
        history: Array.isArray(raw.history) ? raw.history : [],
        confidence: Number.isFinite(raw.confidence) ? Math.max(0, Math.min(1, raw.confidence)) : 0,
        evidenceCount: Number.isFinite(raw.evidenceCount) ? raw.evidenceCount : 0,
        sourceFactIds: Array.isArray(raw.sourceFactIds) ? raw.sourceFactIds : [],
        originalStateKey: typeof raw.stateKey === 'string' ? raw.stateKey : key,
        linkedFacts: (Array.isArray(raw.sourceFactIds) ? raw.sourceFactIds : []).map(id => facts.get(id)).filter(Boolean) };
    });
    try {
      buildStructuredEntityProfiles(states.filter(state => state.status === 'active' && state.managerEnabled !== false));
    } catch {
      throw new MemoryInputError('Snapshot fields are not compatible with entity profiles');
    }
    const fingerprint = createHash('sha256').update(JSON.stringify({ dataset, session: snapshot.sessionId, states })).digest('hex');
    return this.transaction(() => {
      const existing = this.db.prepare('SELECT id FROM collections WHERE owner=? AND project=? AND fingerprint=?')
        .get(owner, project, fingerprint);
      if (existing) return { id: existing.id, duplicate: true };
      const id = randomUUID();
      this.db.prepare('INSERT INTO collections VALUES(?,?,?,?,?,?,?,?,?)').run(id, owner, project, name, dataset,
        text(snapshot.sessionId || name, 'session', 500), text(input.source || 'uploaded snapshot', 'source', 2000),
        fingerprint, new Date().toISOString());
      const insert = this.db.prepare('INSERT INTO states(id,collection,state_key,body) VALUES(?,?,?,?)');
      for (const state of states) {
        const stateId = randomUUID();
        insert.run(stateId, id, state.stateKey, JSON.stringify(state));
        if (state.managerEnabled === false) this.db.prepare('UPDATE states SET enabled=0 WHERE id=?').run(stateId);
      }
      return { id, duplicate: false };
    });
  }
  read(owner, project, id) {
    const collection = this.collection(owner, project, id);
    const states = this.db.prepare('SELECT * FROM states WHERE collection=? ORDER BY rowid').all(id)
      .map(row => ({ id: row.id, revision: row.revision, enabled: Boolean(row.enabled), state: JSON.parse(row.body) }));
    // Profiles are derived, never a second independently editable truth.
    const active = states.filter(s => s.enabled && s.state.status === 'active').map(s => s.state);
    return { collection, states, profiles: buildStructuredEntityProfiles(active) };
  }
  audit(owner, project, collection, id) {
    this.collection(owner, project, collection);
    if (!this.db.prepare('SELECT id FROM states WHERE id=? AND collection=?').get(id, collection)) throw new MemoryInputError('State not found', 404);
    return this.db.prepare('SELECT * FROM audits WHERE state=? ORDER BY id DESC').all(id)
      .map(row => ({ ...row, before: JSON.parse(row.before_json), after: JSON.parse(row.after_json), before_json: undefined, after_json: undefined }));
  }
  update(owner, project, collection, id, input) {
    if (!input || typeof input !== 'object') throw new MemoryInputError('Expected correction object');
    const reason = text(input.reason, 'correction reason', 2000);
    const c = condition(input.condition);
    const value = text(input.value, 'value', 20000);
    if (!statuses.includes(input.status) || typeof input.enabled !== 'boolean' || !Number.isInteger(input.revision)) {
      throw new MemoryInputError('Invalid status, enabled or revision');
    }
    return this.transaction(() => {
      this.collection(owner, project, collection);
      const row = this.db.prepare('SELECT * FROM states WHERE id=? AND collection=?').get(id, collection);
      if (!row) throw new MemoryInputError('State not found', 404);
      if (row.revision !== input.revision) throw new MemoryInputError('State changed; refresh before editing', 409);
      const previous = JSON.parse(row.body);
      const key = JSON.stringify(c) === JSON.stringify(previous.condition) ? row.state_key : createStructuredStateKey(c);
      if (this.db.prepare('SELECT id FROM states WHERE collection=? AND state_key=? AND id<>?').get(collection, key, id)) {
        throw new MemoryInputError('This conditional identity already exists; no automatic merge performed', 409);
      }
      const now = new Date().toISOString();
      const state = { ...previous, condition: c, stateKey: key, value, canonicalValue: value.normalize('NFKC').toLowerCase(),
        status: input.status, manualCorrection: { actor: owner, reason, at: now }, managedUpdatedAt: now };
      // Preserve model evidence/history intact. Human changes have their own audit trail.
      const before = { state: previous, enabled: Boolean(row.enabled), revision: row.revision };
      const after = { state, enabled: input.enabled, revision: row.revision + 1 };
      this.db.prepare('UPDATE states SET state_key=?,body=?,enabled=?,revision=revision+1 WHERE id=?')
        .run(key, JSON.stringify(state), input.enabled ? 1 : 0, id);
      this.db.prepare('INSERT INTO audits(state,actor,reason,before_json,after_json,created) VALUES(?,?,?,?,?,?)')
        .run(id, owner, reason, JSON.stringify(before), JSON.stringify(after), now);
      return after;
    });
  }
}
