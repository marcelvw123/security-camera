import express from 'express';
import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { request } from 'node:http';
import { readFileSync } from 'node:fs';
import path from 'node:path';

export function replayRunner({ root, python }) {
 const router = express.Router();
 let worker, starting;
 const view = () => readFileSync(path.join(root, 'replay_dashboard', 'index.html'), 'utf8');

 function start() {
  if (starting) return starting;
  starting = new Promise((resolve, reject) => {
   const child = spawn(python, ['-m', 'replay_dashboard', '--port', '0'], {
    cwd: root, stdio: ['ignore', 'pipe', 'inherit']
   });
   worker = child;
   const clear = () => { if (worker === child) { worker = undefined; starting = undefined; } };
   const timer = setTimeout(() => { child.kill(); reject(new Error('Replay runner startup timed out')); }, 15000);
   const lines = createInterface({ input: child.stdout });
   lines.on('line', line => {
    const port = /^Replay dashboard at http:\/\/127\.0\.0\.1:(\d+)$/.exec(line)?.[1];
    if (port) { clearTimeout(timer); resolve(Number(port)); }
   });
   child.once('error', error => { clearTimeout(timer); clear(); reject(error); });
   child.once('exit', () => {
    clearTimeout(timer); clear(); reject(new Error('Replay runner stopped'));
   });
  });
  return starting;
 }

 process.once('exit', () => worker?.kill());
 for (const signal of ['SIGTERM', 'SIGINT']) {
  process.once(signal, () => { worker?.kill(); process.exit(0); });
 }

 router.get('/', (_req, res) => {
  const html = view().replace(/<style>[\s\S]*?<\/style>/, '<link rel="stylesheet" href="/replay/runner.css">')
   .replace(/<script>[\s\S]*?<\/script>/, '<script src="/replay/runner.js"></script>')
   .replace('<main>', '<main><nav aria-label="Admin"><a href="/">← Camera Archive</a></nav>');
  res.type('html').send(html);
 });
 router.get('/runner.css', (_req, res) => res.type('css').send(view().split('<style>')[1].split('</style>')[0]));
 router.get('/runner.js', (_req, res) => res.type('js').send(view().split('<script>')[1].split('</script>')[0]
  .replace('const fixtureBase = null;', "const fixtureBase = '/replay/media/';")
  .replaceAll("'/api/replay", "'/replay/api/replay").replaceAll("'/api/cases", "'/replay/api/cases")));

 router.all(['/api/replay', '/api/cases'], async (req, res) => {
  const valid = req.method === 'POST' || (req.method === 'GET' && req.path === '/api/replay');
  if (!valid) return res.sendStatus(405);
  if (req.method === 'POST' && req.get('X-Replay-Action') !== 'run') return res.sendStatus(403);
  const fail = () => {
   if (!res.headersSent) res.status(502).json({error:'The local replay runner is unavailable.'});
   else res.destroy();
  };
  try {
   const port = await start();
   const headers = {};
   for (const name of ['content-length', 'content-type', 'x-replay-action']) {
    if (req.headers[name] !== undefined) headers[name] = req.headers[name];
   }
   const upstream = request({hostname:'127.0.0.1', port, path:req.url, method:req.method, headers}, reply => {
    res.status(reply.statusCode).type(reply.headers['content-type'] || 'application/json');
    reply.on('error', fail);
    reply.pipe(res);
   });
   upstream.setTimeout(180000, () => upstream.destroy(new Error('Replay request timed out')));
   upstream.on('error', fail);
   res.on('close', () => { if (!res.writableEnded) upstream.destroy(); });
   req.pipe(upstream);
  } catch (_) { fail(); }
 });
 return router;
}
