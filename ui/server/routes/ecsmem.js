import express from 'express';
import path from 'node:path';
import os from 'node:os';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { ECSMemService, MemoryInputError } from '../services/ecsmemService.js';
import { ECSMemChat } from '../services/ecsmemChat.js';

const examplesPath = fileURLToPath(new URL('../data/ecsmem/examples.json', import.meta.url));
export function createECSMemRouter(service, model) {
  const router = express.Router();
  const chat = new ECSMemChat(service, model);
  function scope(req) {
    if (req.user?.id === undefined) throw new MemoryInputError('Authentication required', 401);
    const project = req.query.projectPath;
    if (typeof project !== 'string' || !project.trim() || project.length > 2000) throw new MemoryInputError('projectPath required');
    return [String(req.user.id), path.resolve(project)];
  }
  const route = fn => async (req, res) => {
    try { res.json(await fn(req)); }
    catch (e) { res.status(e instanceof MemoryInputError ? e.status : 500).json({ error: e instanceof MemoryInputError ? e.message : 'Memory operation failed' }); }
  };
  const examples = () => {
    try { return JSON.parse(readFileSync(examplesPath, 'utf8')); } catch { return []; }
  };
  router.get('/examples', route(req => { scope(req); return examples().map(({ id, name, dataset, snapshot }) => ({ id, name, dataset, count: snapshot.states.length })); }));
  router.post('/examples/:id', route(req => {
    const keys = scope(req);
    const example = examples().find(x => x.id === req.params.id);
    if (!example) throw new MemoryInputError('Example not found', 404);
    return service.import(...keys, example);
  }));
  router.get('/collections', route(req => service.list(...scope(req))));
  router.post('/collections', route(req => service.import(...scope(req), req.body)));
  router.get('/collections/:id', route(req => service.read(...scope(req), req.params.id)));
  router.get('/collections/:id/states/:state/audit', route(req => service.audit(...scope(req), req.params.id, req.params.state)));
  router.patch('/collections/:id/states/:state', route(req => service.update(...scope(req), req.params.id, req.params.state, req.body)));
  router.get('/chat/config', route(req => { scope(req); return chat.model.status; }));
  router.post('/chat', route(req => chat.create(...scope(req), req.body?.name)));
  router.get('/chat/:id/turns', route(req => chat.turns(...scope(req), req.params.id)));
  router.get('/chat/:id/sharing', route(req => chat.sharing(...scope(req), req.params.id)));
  router.patch('/chat/:id/sharing', route(req => {
    if (typeof req.body?.enabled !== 'boolean') throw new MemoryInputError('共享设置必须为布尔值');
    return chat.sharing(...scope(req), req.params.id, req.body.enabled);
  }));
  router.post('/chat/:id/turns', route(req => chat.send(...scope(req), req.params.id, req.body)));
  router.post('/chat/:id/retry', route(req => chat.send(...scope(req), req.params.id, req.body, true)));
  return router;
}
let handler;
const router = express.Router();
router.use((req, res, next) => {
  handler ??= createECSMemRouter(new ECSMemService(process.env.ECSMEM_DB_PATH || path.join(os.homedir(), '.pilotdeck', 'ecsmem-manager.sqlite')));
  handler(req, res, next);
});
export default router;
