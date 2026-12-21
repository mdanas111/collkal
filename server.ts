import { execFile } from 'node:child_process';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { promisify } from 'node:util';
import express, { NextFunction, Request, Response } from 'express';
import {
  NodeCollkalDatabase,
  runNodeBenchmark,
  seedInitialCollections,
} from './src/server/database';
import { embedTextToVector } from './src/server/embeddings';
import {
  BenchmarkConfig,
  CollectionConfig, 
  CollkalError,
  DatabaseStateResponse,
  DEFAULT_DATABASE_CONFIG,
  DurabilityLevel,
  MetadataFilter,
  plainToPayload,
  Point,
} from './src/shared/types';

const execFileAsync = promisify(execFile);

const PORT = 3000;
const HOST = '0.0.0.0';
const DATA_ROOT = path.resolve(process.cwd(), '.collkal-data');
const QUICKSTART_ROOT = path.resolve(process.cwd(), '.collkal-quickstart');

let db = NodeCollkalDatabase.open(DATA_ROOT, {
  ...DEFAULT_DATABASE_CONFIG,
  durability: 'strict',
  compute: 'cpu',
});
seedInitialCollections(db);

function buildStateResponse(): DatabaseStateResponse {
  const names = db.listCollections();
  return {
    config: db.config,
    storagePath: db.storagePath,
    runtime: db.getRuntimeInfo(),
    collections: names.map((name) => db.collection(name).getSnapshot()),
    diskFiles: db.listDiskFiles(),
  };
}

function getParam(req: Request, key: string): string {
  const raw = req.params[key];
  return Array.isArray(raw) ? raw[0] : raw;
}

const app = express();
app.use(express.json({ limit: '2mb' }));

// Health check
app.get('/api/health', (_req, res) => {
  res.json({ ok: true, runtime: db.getRuntimeInfo() });
});

// Full database state & virtual disk files
app.get('/api/state', (_req, res) => {
  res.json(buildStateResponse());
});

// List collections
app.get('/api/collections', (_req, res) => {
  const collections = db.listCollections().map((name) => db.collection(name).getSnapshot());
  res.json({ collections });
});

// Create collection
app.post('/api/collections', (req, res) => {
  const body = req.body as Partial<CollectionConfig>;
  if (!body || typeof body.name !== 'string' || typeof body.dimension !== 'number') {
    res.status(400).json({ error: 'Invalid collection configuration payload' });
    return;
  }

  const metric = body.metric ?? 'cosine';
  if (!['l2', 'l2Squared', 'innerProduct', 'cosine'].includes(metric)) {
    res.status(400).json({ error: `Invalid distance metric: ${String(metric)}` });
    return;
  }
  const index = body.index ?? 'flat';
  if (!['flat', 'hnsw'].includes(index)) {
    res.status(400).json({ error: `Invalid index type: ${String(index)}` });
    return;
  }

  const created = db.createCollection({
    name: body.name.trim(),
    dimension: body.dimension,
    metric,
    index,
    normalizeVectors: Boolean(body.normalizeVectors),
    hnsw: body.hnsw,
  });

  res.status(201).json({
    collection: created.getSnapshot(),
    state: buildStateResponse(),
  });
});

// Drop collection
app.delete('/api/collections/:name', (req, res) => {
  const name = getParam(req, 'name');
  db.dropCollection(name);
  res.json({ dropped: name, state: buildStateResponse() });
});

// List live points in a collection
app.get('/api/collections/:name/points', (req, res) => {
  const name = getParam(req, 'name');
  const coll = db.collection(name);
  res.json({
    collection: coll.name,
    points: coll.listLivePoints(),
    snapshot: coll.getSnapshot(),
  });
});

// Upsert points (accepts raw vectors or optional `text` field auto-embedded to collection dimension)
app.post('/api/collections/:name/upsert', (req, res) => {
  const name = getParam(req, 'name');
  const coll = db.collection(name);
  const body = req.body as {
    points?: Array<{
      id: string;
      vector?: number[];
      text?: string;
      payload?: Record<string, unknown>;
    }>;
  };

  if (!body || !Array.isArray(body.points) || body.points.length === 0) {
    res.status(400).json({ error: 'Request must include a non-empty points array' });
    return;
  }

  const prepared: Point[] = body.points.map((pt) => {
    if (!pt || typeof pt.id !== 'string') {
      throw new CollkalError('invalidPointID', 'Each point must have a string id');
    }
    const vector = Array.isArray(pt.vector)
      ? pt.vector
      : typeof pt.text === 'string'
        ? embedTextToVector(pt.text, coll.config.dimension)
        : null;

    if (!vector) {
      throw new CollkalError('invalidArgument', `Point "${pt.id}" must provide vector or text`);
    }

    const payloadObj =
      pt.payload && typeof pt.payload === 'object' && !Array.isArray(pt.payload) ? pt.payload : {};

    return {
      id: pt.id,
      vector,
      payload: plainToPayload(payloadObj),
    };
  });

  coll.upsert(prepared);
  res.json({
    upserted: prepared.length,
    points: coll.listLivePoints(),
    state: buildStateResponse(),
  });
});

// Delete points by ID
app.post('/api/collections/:name/delete', (req, res) => {
  const name = getParam(req, 'name');
  const coll = db.collection(name);
  const body = req.body as { ids?: unknown };
  if (!body || !Array.isArray(body.ids) || !body.ids.every((id) => typeof id === 'string')) {
    res.status(400).json({ error: 'Request must include an array of string ids' });
    return;
  }

  coll.delete(body.ids as string[]);
  res.json({
    deleted: body.ids.length,
    points: coll.listLivePoints(),
    state: buildStateResponse(),
  });
});

// Search collection (supports vector OR natural-language text query + metadata filters + ef override)
app.post('/api/collections/:name/search', (req, res) => {
  const name = getParam(req, 'name');
  const coll = db.collection(name);
  const body = req.body as {
    vector?: number[];
    text?: string;
    k?: number;
    withPayload?: boolean;
    withVector?: boolean;
    ef?: number;
    filter?: MetadataFilter;
  };

  const queryVector = Array.isArray(body?.vector)
    ? body.vector
    : typeof body?.text === 'string' && body.text.trim().length > 0
      ? embedTextToVector(body.text, coll.config.dimension)
      : null;

  if (!queryVector) {
    res.status(400).json({ error: 'Provide either a numeric vector array or a non-empty text query' });
    return;
  }

  const k = typeof body.k === 'number' ? body.k : 5;
  const result = coll.search({
    vector: queryVector,
    k,
    withPayload: body.withPayload ?? true,
    withVector: body.withVector ?? false,
    ef: typeof body.ef === 'number' ? body.ef : undefined,
    filter: body.filter,
  });

  res.json({ ...result, queryVector });
});

// Seal mutable overlay into immutable binary VECTORS.bin segment
app.post('/api/collections/:name/seal', (req, res) => {
  const name = getParam(req, 'name');
  const coll = db.collection(name);
  const sealed = coll.seal();
  res.json({
    sealed,
    points: coll.listLivePoints(),
    state: buildStateResponse(),
  });
});

// Compact sealed segments (strip tombstones & superseded rows, reclaim disk bytes)
app.post('/api/collections/:name/compact', (req, res) => {
  const name = getParam(req, 'name');
  const coll = db.collection(name);
  const report = coll.compact();
  res.json({
    report,
    points: coll.listLivePoints(),
    state: buildStateResponse(),
  });
});

// Simulate torn WAL tail for crash-recovery testing
app.post('/api/collections/:name/torn-wal', (req, res) => {
  const name = getParam(req, 'name');
  const coll = db.collection(name);
  coll.injectTornWALTail();
  res.json({ injected: true, state: buildStateResponse() });
});

// Database checkpoint across all collections
app.post('/api/database/checkpoint', (_req, res) => {
  db.checkpoint();
  res.json({ ok: true, state: buildStateResponse() });
});

// Close & Reopen database from real Node.js disk files (triggers CRC-32 verify + WAL replay)
app.post('/api/database/reopen', (_req, res) => {
  db.close();
  db = NodeCollkalDatabase.open(DATA_ROOT);
  res.json({ reopened: true, state: buildStateResponse() });
});

// Update WAL durability policy
app.post('/api/database/durability', (req, res) => {
  const level = (req.body as { durability?: DurabilityLevel })?.durability;
  if (!level || !['relaxed', 'balanced', 'strict'].includes(level)) {
    res.status(400).json({ error: 'Durability must be relaxed, balanced, or strict' });
    return;
  }
  db.updateDurability(level);
  db.close();
  db = NodeCollkalDatabase.open(DATA_ROOT);
  res.json({ durability: level, state: buildStateResponse() });
});

// Run Node.js CPU Flat vs HNSW benchmark
app.post('/api/benchmark', (req, res) => {
  const b = (req.body ?? {}) as Partial<BenchmarkConfig>;
  const metric = b.metric ?? 'cosine';
  if (!['l2', 'l2Squared', 'innerProduct', 'cosine'].includes(metric)) {
    res.status(400).json({ error: `Invalid metric: ${String(metric)}` });
    return;
  }
  const result = runNodeBenchmark({
    vectorCount: Number(b.vectorCount ?? 1500),
    dimension: Number(b.dimension ?? 64),
    queries: Number(b.queries ?? 25),
    k: Number(b.k ?? 10),
    metric,
    m: Number(b.m ?? 16),
    efConstruction: Number(b.efConstruction ?? 100),
    efSearch: Number(b.efSearch ?? 48),
  });
  res.json(result);
});

// Run QuickStart end-to-end verification on isolated Node.js directory
app.post('/api/quickstart', (_req, res) => {
  const lines: string[] = [];
  const temp = NodeCollkalDatabase.open(QUICKSTART_ROOT);
  temp.clearDisk();
  temp.close();

  lines.push(`Node.js ${process.version} (${process.platform}/${process.arch})`);
  lines.push(`Database root: ${QUICKSTART_ROOT}`);
  lines.push('');

  let qdb = NodeCollkalDatabase.open(QUICKSTART_ROOT, {
    ...DEFAULT_DATABASE_CONFIG,
    durability: 'strict',
    compute: 'cpu',
  });

  qdb.createCollection({
    name: 'documents',
    dimension: 3,
    metric: 'cosine',
    index: 'flat',
    normalizeVectors: true,
  });
  lines.push('Created collection "documents" (dim=3, metric=cosine, index=flat, normalizeVectors=true).');

  const docs = qdb.collection('documents');
  docs.upsert([
    { id: 'intro', vector: [1, 0, 0], payload: plainToPayload({ title: 'Introduction' }) },
    { id: 'guide', vector: [0.9, 0.1, 0], payload: plainToPayload({ title: 'User Guide' }) },
    { id: 'api', vector: [0, 1, 0], payload: plainToPayload({ title: 'API Reference' }) },
  ]);
  lines.push('Upserted 3 points: intro, guide, api (appended & fsynced to wal/wal.log).');

  const res1 = docs.search({ vector: [1, 0.05, 0], k: 2, withPayload: true });
  lines.push('');
  lines.push(`Nearest documents for [1, 0.05, 0] (${res1.elapsedMs.toFixed(3)} ms):`);
  for (const hit of res1.hits) {
    const title = hit.payload?.title?.type === 'string' ? hit.payload.title.value : '(untitled)';
    lines.push(`  ${hit.id.padEnd(8)} distance=${hit.distance.toFixed(6)}  title=${title}`);
  }

  docs.seal();
  lines.push('');
  lines.push('Sealed mutable overlay -> binary VECTORS.bin + CRC-32 trailer + MANIFEST.json.');

  qdb.close();
  lines.push('Closed database cleanly. Reopening from disk...');

  qdb = NodeCollkalDatabase.open(QUICKSTART_ROOT);
  const reopened = qdb.collection('documents');
  const snap = reopened.getSnapshot();
  lines.push(`Reopened collections: [${qdb.listCollections().join(', ')}]`);
  lines.push(
    `Loaded ${snap.recoveryReport.loadedSegments} sealed segment(s), verified ${snap.recoveryReport.verifiedChecksums} IEEE CRC-32 checksums.`
  );
  lines.push(`Live points verified on disk: ${reopened.count()}`);

  const diskFiles = qdb.listDiskFiles();
  lines.push('');
  lines.push('Real files written on Node.js filesystem:');
  for (const f of diskFiles) {
    lines.push(`  ${f.path} (${f.bytes} bytes)`);
  }

  qdb.close();
  res.json({ lines });
});

// Run native Python 3 Collkal QuickStart script (fixed hardcoded path, no shell)
app.post('/api/quickstart/python', async (_req, res, next) => {
  try {
    const scriptPath = path.resolve(process.cwd(), 'python', 'examples', 'quickstart.py');
    const { stdout, stderr } = await execFileAsync('python3', [scriptPath], {
      cwd: process.cwd(),
      timeout: 10_000,
      maxBuffer: 256 * 1024,
    });
    const combined = [stdout, stderr].filter(Boolean).join('\n').trim();
    res.json({ lines: combined ? combined.split('\n') : ['Python QuickStart completed.'] });
  } catch (err) {
    next(err);
  }
});

// Compile and run native C++20 Collkal QuickStart binary (fixed hardcoded paths, no shell)
app.post('/api/quickstart/cpp', async (_req, res, next) => {
  const buildDir = await fs.mkdtemp(path.join(os.tmpdir(), 'collkal-cpp-'));
  try {
    const includeDir = path.resolve(process.cwd(), 'cpp', 'include');
    const sourcePath = path.resolve(process.cwd(), 'cpp', 'examples', 'quickstart.cpp');
    const binaryPath = path.join(buildDir, 'CollkalExample');
    const cxx = process.env.CXX && /^[a-zA-Z0-9_./+-]+$/.test(process.env.CXX) ? process.env.CXX : 'g++';

    await execFileAsync(
      cxx,
      ['-std=c++20', '-O2', '-Wall', '-Wextra', `-I${includeDir}`, sourcePath, '-o', binaryPath],
      {
        cwd: process.cwd(),
        timeout: 15_000,
        maxBuffer: 256 * 1024,
      }
    );

    const { stdout, stderr } = await execFileAsync(binaryPath, [], {
      cwd: process.cwd(),
      timeout: 10_000,
      maxBuffer: 256 * 1024,
    });
    const combined = [stdout, stderr].filter(Boolean).join('\n').trim();
    res.json({ lines: combined ? combined.split('\n') : ['C++20 QuickStart completed.'] });
  } catch (err) {
    next(err);
  } finally {
    await fs.rm(buildDir, { recursive: true, force: true }).catch(() => {});
  }
});

// Error handler
app.use((err: unknown, _req: Request, res: Response, _next: NextFunction) => {
  if (err instanceof CollkalError) {
    const statusMap: Record<string, number> = {
      collectionNotFound: 404,
      collectionExists: 409,
      corrupted: 500,
      closed: 409,
    };
    const status = statusMap[err.code] ?? 400;
    res.status(status).json({ error: err.message, code: err.code });
    return;
  }
  const message = err instanceof Error ? err.message : 'Internal server error';
  res.status(500).json({ error: message });
});

async function startServer() {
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
    console.log(`Collkal Node.js server listening on http://${HOST}:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start Collkal server:', err);
  process.exit(1);
});
