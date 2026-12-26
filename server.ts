import { ChildProcess, spawn } from 'node:child_process';
import crypto from 'node:crypto';
import http from 'node:http';
import path from 'node:path';
import express, { Request, Response } from 'express';

const IS_PROD = process.env.NODE_ENV === 'production';
const PORT = IS_PROD ? Number(process.env.PORT) || 3000 : 3000;
const HOST = process.env.COLLKAL_HOST?.trim() || (IS_PROD ? '0.0.0.0' : '127.0.0.1');
const DATA_ROOT = path.resolve(
  process.cwd(),
  process.env.COLLKAL_DATA_DIR?.trim() || '.collkal-data'
);
const PY_DIR = path.resolve(process.cwd(), 'python');
const INTERNAL_PY_TOKEN = crypto.randomBytes(32).toString('hex');
const API_TOKEN = process.env.COLLKAL_API_TOKEN?.trim() || '';

function safeTokenEqual(provided: string, expected: string): boolean {
  const a = Buffer.from(provided, 'utf8');
  const b = Buffer.from(expected, 'utf8');
  if (a.length !== b.length) return false;
  return crypto.timingSafeEqual(a, b);
}

function getExpectedHost(req: Request): string {
  const fwd = req.headers['x-forwarded-host'];
  const raw = Array.isArray(fwd) ? fwd[0] : fwd;
  if (raw) {
    return raw.split(',')[0].trim().toLowerCase();
  }
  return (req.headers.host || '').trim().toLowerCase();
}

function isOriginAllowed(req: Request): boolean {
  const origin = req.headers.origin;
  if (!origin) return true;
  let originHost = '';
  try {
    originHost = new URL(origin).host.toLowerCase();
  } catch {
    return false;
  }
  const expectedHost = getExpectedHost(req);
  if (!expectedHost) return false;
  return originHost === expectedHost;
}

function hasRequestBody(req: Request): boolean {
  const len = Number(req.headers['content-length'] || '0');
  if (Number.isFinite(len) && len > 0) return true;
  const te = req.headers['transfer-encoding'];
  return typeof te === 'string' && te.toLowerCase().includes('chunked');
}

function authorizeRequest(req: Request, res: Response): boolean {
  if (req.path === '/health' && req.method === 'GET') {
    return true;
  }

  if (API_TOKEN) {
    const authHeader = req.headers.authorization || '';
    const bearer = authHeader.toLowerCase().startsWith('bearer ')
      ? authHeader.slice(7).trim()
      : '';
    const headerToken = typeof req.headers['x-collkal-token'] === 'string'
      ? req.headers['x-collkal-token'].trim()
      : '';
    const candidate = bearer || headerToken;
    if (!candidate || !safeTokenEqual(candidate, API_TOKEN)) {
      res.status(401).json({ error: 'Authentication token required' });
      return false;
    }
  }

  const isMutating = ['POST', 'PUT', 'PATCH', 'DELETE'].includes(req.method.toUpperCase());
  if (isMutating && !isOriginAllowed(req)) {
    res.status(403).json({ error: 'Cross-origin request blocked' });
    return false;
  }

  if (['POST', 'PUT', 'PATCH'].includes(req.method.toUpperCase()) && hasRequestBody(req)) {
    const ct = (req.headers['content-type'] || '').toLowerCase();
    if (!ct.startsWith('application/json')) {
      res.status(415).json({ error: 'Content-Type must be application/json' });
      return false;
    }
  }

  return true;
}

function startPythonBackend(): Promise<{ proc: ChildProcess; port: number }> {
  return new Promise((resolve, reject) => {
    const proc = spawn('python3', ['-m', 'collkal', '--root', DATA_ROOT, 'workbench', '--port', '0'], {
      cwd: process.cwd(),
      env: {
        ...process.env,
        PYTHONPATH: PY_DIR,
        PYTHONUNBUFFERED: '1',
        COLLKAL_WORKBENCH_TOKEN: INTERNAL_PY_TOKEN,
      },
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
  app.disable('x-powered-by');
  app.use('/api', (req, res) => {
    if (!authorizeRequest(req, res)) {
      return;
    }

    const forwardHeaders: http.OutgoingHttpHeaders = {
      ...req.headers,
      host: `127.0.0.1:${pyPort}`,
      'x-collkal-token': INTERNAL_PY_TOKEN,
    };
    const expectedHost = getExpectedHost(req);
    if (expectedHost) {
      forwardHeaders['x-forwarded-host'] = expectedHost;
    }

    const upstream = http.request(
      {
        hostname: '127.0.0.1',
        port: pyPort,
        path: req.originalUrl,
        method: req.method,
        headers: forwardHeaders,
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
