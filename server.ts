import { ChildProcess, spawn } from 'node:child_process';
import http from 'node:http';
import path from 'node:path';
import express from 'express';

const PORT = 3000;
const HOST = '0.0.0.0';
const DATA_ROOT = path.resolve(process.cwd(), '.collkal-data');
const PY_DIR = path.resolve(process.cwd(), 'python');

function startPythonBackend(): Promise<{ proc: ChildProcess; port: number }> {
  return new Promise((resolve, reject) => {
    const proc = spawn('python3', ['-m', 'collkal', '--root', DATA_ROOT, 'workbench', '--port', '0'], {
      cwd: process.cwd(),
      env: { ...process.env, PYTHONPATH: PY_DIR, PYTHONUNBUFFERED: '1' },
      stdio: ['ignore', 'pipe', 'pipe'],
    });

    let settled = false;
    let buf = '';
    const timeout = setTimeout(() => {
      if (!settled) {
        settled = true;
        proc.kill('SIGTERM');
        reject(new Error('Timed out waiting for Collkal Python workbench backend'));
      }
    }, 10_000);

    proc.stdout.on('data', (chunk: Buffer) => {
      buf += chunk.toString('utf8');
      const match = buf.match(/COLLKAL_WORKBENCH_PORT=(\d+)/);
      if (match && !settled) { 
        settled = true;
        clearTimeout(timeout);
        resolve({ proc, port: Number(match[1]) });
      }
    });

    proc.stderr.on('data', (chunk: Buffer) => {
      process.stderr.write(chunk);
    });

    proc.on('exit', (code) => {
      if (!settled) {
        settled = true;
        clearTimeout(timeout);
        reject(new Error(`Python backend exited early with code ${code ?? -1}`));
      }
    });
  });
}

async function startServer() {
  const { proc, port: pyPort } = await startPythonBackend();
  const cleanup = () => {
    if (!proc.killed) proc.kill('SIGTERM');
  };
  process.on('SIGINT', () => { cleanup(); process.exit(0); });
  process.on('SIGTERM', () => { cleanup(); process.exit(0); });
  process.on('exit', cleanup);

  const app = express();
  app.use('/api', (req, res) => {
    const upstream = http.request(
      {
        hostname: '127.0.0.1',
        port: pyPort,
        path: req.originalUrl,
        method: req.method,
        headers: { ...req.headers, host: `127.0.0.1:${pyPort}` },
      },
      (upRes) => {
        res.status(upRes.statusCode ?? 502);
        for (const [k, v] of Object.entries(upRes.headers)) {
          if (v !== undefined && k.toLowerCase() !== 'transfer-encoding') res.setHeader(k, v);
        }
        upRes.pipe(res);
      }
    );
    upstream.on('error', (err) => {
      if (!res.headersSent) res.status(502).json({ error: `Python backend error: ${err.message}` });
    });
    req.pipe(upstream); 
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true, hmr: false },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('/{*splat}', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, HOST, () => {
    console.log(`Collkal workbench listening on http://${HOST}:${PORT} (Python engine :${pyPort})`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start Collkal server:', err);
  process.exit(1);
});
