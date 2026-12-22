import { ChangeEvent, FormEvent, useMemo, useState } from 'react';
import { Plus, Trash2, Upload } from 'lucide-react';
import { collkalApi } from '../api';
import {
  CollectionSnapshot,
  DatabaseStateResponse,
  LivePointInspection,
  payloadToPlain,
} from '../shared/types';

interface PointsPanelProps {
  collection: CollectionSnapshot;
  points: LivePointInspection[];
  onUpdated: (state: DatabaseStateResponse, points: LivePointInspection[], message: string) => void;
}

export function PointsPanel({ collection, points, onUpdated }: PointsPanelProps) {
  const [inputMode, setInputMode] = useState<'text' | 'vector'>(
    collection.config.dimension >= 16 ? 'text' : 'vector'
  );
  const [pointId, setPointId] = useState('');
  const [textBody, setTextBody] = useState('');
  const [vectorText, setVectorText] = useState(() =>
    Array.from({ length: collection.config.dimension }, (_, i) => (i === 0 ? '0.8' : '0.2')).join(', ')
  );
  const [payloadText, setPayloadText] = useState('{"title": "New Document", "category": "storage", "year": 2026}');
  const [filterText, setFilterText] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Bulk import / chunking state
  const [importOpen, setImportOpen] = useState(false);
  const [importFormat, setImportFormat] = useState<'markdown' | 'json' | 'csv'>('markdown');
  const [importText, setImportText] = useState('');
  const [chunkSize, setChunkSize] = useState('320');
  const [chunkOverlap, setChunkOverlap] = useState('60');
  const [importPrefix, setImportPrefix] = useState('import');

  const filteredPoints = useMemo(() => {
    const q = filterText.trim().toLowerCase();
    if (!q) return points;
    return points.filter((p) => {
      if (p.id.toLowerCase().includes(q)) return true;
      if (p.source.toLowerCase().includes(q)) return true;
      return JSON.stringify(payloadToPlain(p.payload)).toLowerCase().includes(q);
    });
  }, [points, filterText]);

  const handleUpsert = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setBusy(true);
    try {
      let parsedPayload: Record<string, unknown> = {};
      if (payloadText.trim().length > 0) {
        const raw = JSON.parse(payloadText);
        if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
          throw new Error('Payload must be a JSON object');
        }
        parsedPayload = raw as Record<string, unknown>;
      }

      const id = pointId.trim();
      if (inputMode === 'text') {
        if (!textBody.trim()) {
          throw new Error('Enter text to embed and index');
        }
        const payloadWithBody = { body: textBody.trim(), ...parsedPayload };
        const res = await collkalApi.upsertPoints(collection.name, [
          { id, text: textBody.trim(), payload: payloadWithBody },
        ]);
        setPointId('');
        setTextBody('');
        onUpdated(res.state, res.points, `Embedded & upserted "${id}" into "${collection.name}"`);
      } else {
        const vec = vectorText
          .replace(/^\[|\]$/g, '')
          .split(/[,\s]+/)
          .filter((s) => s.length > 0)
          .map((s) => Number(s));

        if (vec.some((n) => Number.isNaN(n))) {
          throw new Error('Vector must contain comma-separated numbers');
        }

        const res = await collkalApi.upsertPoints(collection.name, [
          { id, vector: vec, payload: parsedPayload },
        ]);
        setPointId('');
        onUpdated(res.state, res.points, `Upserted point "${id}" into "${collection.name}"`);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleGenerateBatch = async () => {
    setError(null);
    setBusy(true);
    const dim = collection.config.dimension;
    const base = points.length + 1;
    const categories = ['storage', 'indexing', 'query', 'math', 'runtime'];

    const batch = Array.from({ length: 10 }, (_, idx) => {
      const id = `vec-${String(base + idx).padStart(3, '0')}`;
      const vec: number[] = Array.from({ length: dim }, () =>
        Number((Math.random() * 2 - 1).toFixed(3))
      );
      const normSq = vec.reduce((sum, v) => sum + v * v, 0);
      if (normSq === 0) vec[0] = 1;
      return {
        id,
        vector: vec,
        payload: {
          title: `Synthetic Sample ${base + idx}`,
          category: categories[(base + idx) % categories.length],
          year: 2025 + ((base + idx) % 2),
        },
      };
    });

    try {
      const res = await collkalApi.upsertPoints(collection.name, batch);
      onUpdated(res.state, res.points, `Upserted 10 sample vectors into "${collection.name}"`);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleDelete = async (id: string) => {
    setError(null);
    setBusy(true);
    try {
      const res = await collkalApi.deletePoints(collection.name, [id]);
      onUpdated(res.state, res.points, `Deleted "${id}" (tombstone written to WAL)`);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleEditPrefill = (pt: LivePointInspection) => {
    setInputMode('vector');
    setPointId(pt.id);
    setVectorText(pt.vector.map((n) => Number(n.toFixed(4))).join(', '));
    setPayloadText(JSON.stringify(payloadToPlain(pt.payload)));
  };

  const chunkText = (raw: string, size: number, overlap: number): string[] => {
    const clean = raw.replace(/\r\n/g, '\n').trim();
    if (!clean) return [];
    const step = Math.max(40, size - overlap);
    const chunks: string[] = [];
    for (let i = 0; i < clean.length; i += step) {
      const slice = clean.slice(i, i + size).trim();
      if (slice.length > 0) chunks.push(slice);
      if (i + size >= clean.length) break;
    }
    return chunks;
  };

  const handleImportFile = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const ext = file.name.toLowerCase();
    if (ext.endsWith('.json')) setImportFormat('json');
    else if (ext.endsWith('.csv')) setImportFormat('csv');
    else setImportFormat('markdown');
    setImportPrefix(file.name.replace(/\.[^.]+$/, '').replace(/[^a-zA-Z0-9_-]/g, '-').slice(0, 24) || 'import');
    setImportText(await file.text());
    e.target.value = '';
  };

  const handleBulkImport = async () => {
    setError(null);
    setBusy(true);
    try {
      const size = Math.max(80, Math.min(4000, Number.parseInt(chunkSize, 10) || 320));
      const overlap = Math.max(0, Math.min(size - 20, Number.parseInt(chunkOverlap, 10) || 60));
      const prefix = importPrefix.trim().replace(/[^a-zA-Z0-9._-]/g, '-') || 'import';
      const batch: Array<{ id: string; text?: string; vector?: number[]; payload?: Record<string, unknown> }> = [];

      if (importFormat === 'json') {
        const parsed = JSON.parse(importText) as unknown;
        const arr = Array.isArray(parsed) ? parsed : [parsed];
        arr.forEach((item, idx) => {
          if (typeof item !== 'object' || item === null) return;
          const obj = item as Record<string, unknown>;
          const id = typeof obj.id === 'string' && obj.id.trim() ? obj.id.trim() : `${prefix}-${idx + 1}`;
          if (Array.isArray(obj.vector)) {
            batch.push({
              id,
              vector: obj.vector.map(Number),
              payload: typeof obj.payload === 'object' && obj.payload !== null ? (obj.payload as Record<string, unknown>) : {},
            });
          } else {
            const text = String(obj.text ?? obj.body ?? obj.content ?? JSON.stringify(obj));
            batch.push({ id, text, payload: { ...obj, body: text } });
          }
        });
      } else if (importFormat === 'csv') {
        const lines = importText.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
        if (lines.length < 2) throw new Error('CSV must include a header row and at least one data row');
        const splitCsvRow = (line: string) => {
          const cols: string[] = [];
          let cur = '';
          let inQ = false;
          for (let i = 0; i < line.length; i++) {
            const ch = line[i];
            if (ch === '"') inQ = !inQ;
            else if (ch === ',' && !inQ) {
              cols.push(cur.trim());
              cur = '';
            } else cur += ch;
          }
          cols.push(cur.trim());
          return cols;
        };
        const headers = splitCsvRow(lines[0]);
        for (let r = 1; r < lines.length; r++) {
          const cols = splitCsvRow(lines[r]);
          const row: Record<string, unknown> = {};
          headers.forEach((h, i) => {
            row[h || `col_${i}`] = cols[i] ?? '';
          });
          const id = String(row.id ?? `${prefix}-${r}`).trim() || `${prefix}-${r}`;
          const text = String(row.text ?? row.body ?? row.content ?? row.title ?? Object.values(row).join(' '));
          batch.push({ id, text, payload: { ...row, body: text } });
        }
      } else {
        const sections = importText
          .split(/\n(?=#+\s)/)
          .map((s) => s.trim())
          .filter(Boolean);
        let idx = 1;
        for (const sec of sections.length > 0 ? sections : [importText]) {
          const headingMatch = sec.match(/^#+\s*(.+)/);
          const title = headingMatch ? headingMatch[1].trim() : `${prefix} chunk ${idx}`;
          const chunks = chunkText(sec, size, overlap);
          for (const ch of chunks) {
            batch.push({
              id: `${prefix}-${String(idx).padStart(3, '0')}`,
              text: ch,
              payload: { title, body: ch, source: 'markdown-import', chunk: idx },
            });
            idx += 1;
          }
        }
      }

      if (batch.length === 0) throw new Error('No records found to import');
      const res = await collkalApi.upsertPoints(collection.name, batch);
      setImportText('');
      setImportOpen(false);
      onUpdated(res.state, res.points, `Imported ${batch.length} record(s)/chunk(s) from ${importFormat.toUpperCase()} into "${collection.name}"`);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-5 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-2">
              <Upload className="w-4 h-4 text-blue-600" />
              Bulk Import &amp; Document Chunking
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
              Ingest JSON arrays, CSV tables, or Markdown files with local sliding-window chunking and automatic embedding.
            </p>
          </div>
          <button
            type="button"
            onClick={() => setImportOpen((o) => !o)}
            className="px-3 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 rounded-md hover:bg-slate-200 dark:hover:bg-slate-700 transition-colors"
          >
            {importOpen ? 'Hide Importer' : 'Open Importer'}
          </button>
        </div>

        {importOpen && (
          <div className="pt-3 border-t border-slate-100 dark:border-slate-800 space-y-3">
            <div className="flex flex-wrap items-end gap-3">
              <div>
                <label className="block text-[11px] font-medium text-slate-600 dark:text-slate-400 mb-1">Format</label>
                <select
                  value={importFormat}
                  onChange={(e) => setImportFormat(e.target.value as 'markdown' | 'json' | 'csv')}
                  className="px-2.5 py-1.5 text-xs bg-white dark:bg-slate-950 border border-slate-300 dark:border-slate-700 rounded-md"
                >
                  <option value="markdown">Markdown / Text</option>
                  <option value="json">JSON Array</option>
                  <option value="csv">CSV Rows</option>
                </select>
              </div>
              <div>
                <label className="block text-[11px] font-medium text-slate-600 dark:text-slate-400 mb-1">ID Prefix</label>
                <input
                  type="text"
                  value={importPrefix}
                  onChange={(e) => setImportPrefix(e.target.value)}
                  className="w-28 px-2.5 py-1.5 text-xs font-mono bg-white dark:bg-slate-950 border border-slate-300 dark:border-slate-700 rounded-md"
                />
              </div>
              {importFormat === 'markdown' && (
                <>
                  <div>
                    <label className="block text-[11px] font-medium text-slate-600 dark:text-slate-400 mb-1">Chunk Chars</label>
                    <input
                      type="number"
                      min={80}
                      max={4000}
                      value={chunkSize}
                      onChange={(e) => setChunkSize(e.target.value)}
                      className="w-24 px-2.5 py-1.5 text-xs font-mono tabular-nums bg-white dark:bg-slate-950 border border-slate-300 dark:border-slate-700 rounded-md"
                    />
                  </div>
                  <div>
                    <label className="block text-[11px] font-medium text-slate-600 dark:text-slate-400 mb-1">Overlap</label>
                    <input
                      type="number"
                      min={0}
                      max={1000}
                      value={chunkOverlap}
                      onChange={(e) => setChunkOverlap(e.target.value)}
                      className="w-20 px-2.5 py-1.5 text-xs font-mono tabular-nums bg-white dark:bg-slate-950 border border-slate-300 dark:border-slate-700 rounded-md"
                    />
                  </div>
                </>
              )}
              <label className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 bg-white dark:bg-slate-800 border border-slate-300 dark:border-slate-700 rounded-md hover:bg-slate-50 dark:hover:bg-slate-700 cursor-pointer">
                <Upload className="w-3.5 h-3.5" />
                Load File
                <input
                  type="file"
                  accept=".md,.txt,.json,.csv"
                  className="hidden"
                  onChange={(e) => void handleImportFile(e)}
                />
              </label>
            </div>

            <textarea
              rows={5}
              value={importText}
              onChange={(e) => setImportText(e.target.value)}
              placeholder={
                importFormat === 'json'
                  ? '[{"id": "note-1", "text": "Write-ahead log durability", "category": "storage"}]'
                  : importFormat === 'csv'
                    ? 'id,title,category,body\nnote-1,WAL Design,storage,CRC-32 framed records'
                    : '# Storage Architecture\nWrite-ahead logs persist every write before mutating memory...'
              }
              className="w-full px-3 py-2 text-xs font-mono bg-white dark:bg-slate-950 border border-slate-300 dark:border-slate-700 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600"
            />

            <div className="flex justify-end">
              <button
                type="button"
                disabled={busy || !importText.trim()}
                onClick={() => void handleBulkImport()}
                className="inline-flex items-center gap-1.5 px-4 py-1.5 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 disabled:opacity-50 transition-colors"
              >
                <Upload className="w-3.5 h-3.5" />
                Embed &amp; Import
              </button>
            </div>
          </div>
        )}
      </div>

      <form
        onSubmit={handleUpsert}
        className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-5 space-y-4"
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">Upsert Point</h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Appends a CRC-32 framed record to Node.js <span className="font-mono">wal/wal.log</span> and updates live memory.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <div className="flex items-center gap-1 p-0.5 bg-slate-100 rounded-md">
              <button
                type="button"
                onClick={() => setInputMode('text')}
                className={`px-2.5 py-1 text-xs font-medium rounded transition-colors ${
                  inputMode === 'text' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
                }`}
              >
                Text Doc
              </button>
              <button
                type="button"
                onClick={() => setInputMode('vector')}
                className={`px-2.5 py-1 text-xs font-medium rounded transition-colors ${
                  inputMode === 'vector' ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600'
                }`}
              >
                Raw Vector
              </button>
            </div>
            <button
              type="button"
              disabled={busy}
              onClick={handleGenerateBatch}
              className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
            >
              Insert 10 Sample Vectors
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
          <div className="lg:col-span-3">
            <label htmlFor="point-id" className="block text-xs font-medium text-slate-700 mb-1.5">
              Point ID
            </label>
            <input
              id="point-id"
              type="text"
              required
              value={pointId}
              onChange={(e) => setPointId(e.target.value)}
              placeholder="doc-note-1"
              className="w-full px-3 py-2 text-sm font-mono bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600 focus:border-blue-600"
            />
          </div>

          <div className="lg:col-span-4">
            {inputMode === 'text' ? (
              <>
                <label htmlFor="point-text" className="block text-xs font-medium text-slate-700 mb-1.5">
                  Document Text (embedded to {collection.config.dimension}D)
                </label>
                <input
                  id="point-text"
                  type="text"
                  required
                  value={textBody}
                  onChange={(e) => setTextBody(e.target.value)}
                  placeholder="Describe a concept to embed..."
                  className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600 focus:border-blue-600"
                />
              </>
            ) : (
              <>
                <label htmlFor="point-vector" className="block text-xs font-medium text-slate-700 mb-1.5">
                  Vector ({collection.config.dimension} floats)
                </label>
                <input
                  id="point-vector"
                  type="text"
                  required
                  value={vectorText}
                  onChange={(e) => setVectorText(e.target.value)}
                  className="w-full px-3 py-2 text-sm font-mono bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600 focus:border-blue-600"
                />
              </>
            )}
          </div>

          <div className="lg:col-span-5">
            <label htmlFor="point-payload" className="block text-xs font-medium text-slate-700 mb-1.5">
              Payload JSON
            </label>
            <div className="flex gap-2">
              <input
                id="point-payload"
                type="text"
                value={payloadText}
                onChange={(e) => setPayloadText(e.target.value)}
                className="flex-1 min-w-0 px-3 py-2 text-sm font-mono bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600 focus:border-blue-600"
              />
              <button
                type="submit"
                disabled={busy}
                className="inline-flex items-center gap-1.5 px-4 py-2 text-sm font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
              >
                <Plus className="w-4 h-4" />
                Upsert
              </button>
            </div>
          </div>
        </div>

        {error && (
          <div className="px-3 py-2.5 text-xs text-red-800 bg-red-50 border border-red-200 rounded-md">
            {error}
          </div>
        )}
      </form>

      <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2 text-xs text-slate-500">
            <h3 className="text-sm font-semibold text-slate-900">Live Points</h3>
            <span aria-hidden="true">·</span>
            <span className="font-mono tabular-nums">{points.length} live</span>
            <span aria-hidden="true">·</span>
            <span className="font-mono tabular-nums">{collection.tombstoneCount} tombstones</span>
          </div>

          <input
            type="search"
            value={filterText}
            onChange={(e) => setFilterText(e.target.value)}
            placeholder="Filter by ID, segment, or payload..."
            className="w-full sm:w-64 px-3 py-1.5 text-xs bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600 focus:border-blue-600"
          />
        </div>

        {filteredPoints.length === 0 ? (
          <div className="px-5 py-10 text-center text-sm text-slate-500">
            {points.length === 0
              ? 'No points in this collection yet. Use the form above or click "Insert 10 Sample Vectors".'
              : 'No points match the current filter.'}
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-xs font-medium text-slate-500">
                  <th className="py-2.5 px-4">Point ID</th>
                  <th className="py-2.5 px-4">Stored Vector</th>
                  <th className="py-2.5 px-4">Payload</th>
                  <th className="py-2.5 px-4">Location</th>
                  <th className="py-2.5 px-4 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-xs">
                {filteredPoints.map((pt) => (
                  <tr key={pt.id} className="hover:bg-slate-50/70 transition-colors">
                    <td className="py-2.5 px-4 font-mono font-semibold text-slate-900 whitespace-nowrap">
                      {pt.id}
                    </td>
                    <td className="py-2.5 px-4 font-mono text-slate-700 tabular-nums max-w-[240px] truncate">
                      [{pt.vector.slice(0, 6).map((v) => v.toFixed(3)).join(', ')}
                      {pt.vector.length > 6 ? `, … (${pt.vector.length}d)` : ''}]
                    </td>
                    <td className="py-2.5 px-4 font-mono text-slate-600 max-w-[280px] truncate">
                      {Object.keys(pt.payload).length > 0
                        ? JSON.stringify(payloadToPlain(pt.payload))
                        : '—'}
                    </td>
                    <td className="py-2.5 px-4 font-mono text-slate-600 whitespace-nowrap">
                      {pt.source}
                    </td>
                    <td className="py-2.5 px-4 text-right whitespace-nowrap">
                      <button
                        type="button"
                        onClick={() => handleEditPrefill(pt)}
                        className="text-xs font-medium text-blue-600 hover:text-blue-800 mr-3 transition-colors"
                      >
                        Edit
                      </button>
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() => handleDelete(pt.id)}
                        className="inline-flex items-center gap-1 text-xs font-medium text-red-600 hover:text-red-800 disabled:opacity-40 transition-colors"
                        aria-label={`Delete point ${pt.id}`}
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                        Delete
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
