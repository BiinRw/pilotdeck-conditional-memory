// Loopback-only demo. Production integration uses the authenticated main server.
import express from 'express';
import { createServer } from 'vite';
import react from '@vitejs/plugin-react';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { ECSMemService } from './services/ecsmemService.js';
import { createECSMemRouter } from './routes/ecsmem.js';
const uiRoot = fileURLToPath(new URL('../', import.meta.url));
const port = Number(process.env.ECSMEM_DEMO_PORT || 5199);
if (!Number.isInteger(port) || port < 1024 || port > 65535) throw new Error('Invalid demo port');
const service = new ECSMemService(process.env.ECSMEM_DB_PATH || path.join(uiRoot, '../.data/ecsmem-demo.sqlite'));
const app = express();
app.use((req, res, next) => {
  const hosts = new Set([`127.0.0.1:${port}`, `localhost:${port}`]);
  if (!hosts.has(req.headers.host)) return res.status(403).end();
  if (req.headers.origin && ![`http://127.0.0.1:${port}`, `http://localhost:${port}`].includes(req.headers.origin)) return res.status(403).end();
  next();
});
app.use(express.json({ limit: '20mb' }));
app.use('/api/ecsmem', (req, _res, next) => { req.user = { id: 'local-demo' }; next(); }, createECSMemRouter(service));
app.get('/', (_req, res) => res.redirect('/ecsmem-demo.html'));
const vite = await createServer({ root: uiRoot, configFile: false, plugins: [react()],
  server: { middlewareMode: true, hmr: { port: port + 1, host: '127.0.0.1' } },
  define: { 'import.meta.env.VITE_DISABLE_LOCAL_AUTH': JSON.stringify('true') },
});
app.use(vite.middlewares);
const server = app.listen(port, '127.0.0.1', () => console.log(`ECSMem demo: http://127.0.0.1:${port}/ecsmem-demo.html`));
async function close() { server.close(); await vite.close(); service.close(); }
process.once('SIGTERM', close);
process.once('SIGINT', close);
