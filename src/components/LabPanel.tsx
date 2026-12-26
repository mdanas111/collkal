import { useEffect, useState } from 'react';
import {
  collkalApi,
  LabAnomaliesResponse,
  LabCodecsResponse,
  LabPlanResponse,
  LabTunerResponse,
  LabVersionDiff,
  LabVersionHistory,
} from '../api';
import {
  CollectionSnapshot,
  DatabaseStateResponse,
  LivePointInspection,
  SchemaInferenceReport,
} from '../shared/types';

type LabTool = 'tuner' | 'codecs' | 'anomalies' | 'planner' | 'versions' | 'schema';

interface Props {
  collection: CollectionSnapshot;
  onRolledBack: (state: DatabaseStateResponse, points: LivePointInspection[], msg: string) => void;
}

const TOOLS: Array<{ id: LabTool; label: string }> = [
  { id: 'tuner', label: 'Tuner' },
  { id: 'codecs', label: 'Codecs' },
  { id: 'anomalies', label: 'Anomalies' },
  { id: 'planner', label: 'Planner' },
  { id: 'schema', label: 'Schema' },
  { id: 'versions', label: 'Versions' },
];

export function LabPanel({ collection, onRolledBack }: Props) {
  const [tool, setTool] = useState<LabTool>('tuner');
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const [tunerTarget, setTunerTarget] = useState(0.9);
  const [tunerData, setTunerData] = useState<LabTunerResponse | null>(null);
  const [codecData, setCodecData] = useState<LabCodecsResponse | null>(null);

  const [anomMethod, setAnomMethod] = useState<'lof' | 'knn' | 'zscore' | 'mahalanobis'>('knn');
  const [anomData, setAnomData] = useState<LabAnomaliesResponse | null>(null);

  const [simScale, setSimScale] = useState(25000);
  const [planText, setPlanText] = useState(true);
  const [planFilter, setPlanFilter] = useState(true);
  const [planSel, setPlanSel] = useState(0.15);
  const [planData, setPlanData] = useState<LabPlanResponse | null>(null);

  const [schemaData, setSchemaData] = useState<SchemaInferenceReport | null>(null);

  const [versions, setVersions] = useState<LabVersionHistory | null>(null);
  const [commitMsg, setCommitMsg] = useState('snapshot checkpoint');
  const [commitTag, setCommitTag] = useState('');
  const [fromRef, setFromRef] = useState('');
  const [toRef, setToRef] = useState('');
  const [diff, setDiff] = useState<LabVersionDiff | null>(null);

  useEffect(() => {
    setTunerData(null);
    setCodecData(null);
    setAnomData(null);
    setPlanData(null);
    setSchemaData(null);
    setDiff(null);
    setErr(null);
    void collkalApi
      .getLabVersions(collection.name)
      .then((h) => {
        setVersions(h);
        setToRef(h.commits[0]?.versionId ?? '');
        setFromRef(h.commits[1]?.versionId ?? h.commits[0]?.versionId ?? '');
      })
      .catch(() => setVersions(null));
    void collkalApi
      .getCollectionSchema(collection.name)
      .then(setSchemaData)
      .catch(() => setSchemaData(null));
  }, [collection.name]);

  const run = async (fn: () => Promise<void>) => {
    setBusy(true);
    setErr(null);
    try {
      await fn();
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const maxLat = Math.max(0.01, ...(tunerData?.points.map((p) => p.meanLatencyMs) ?? [0.01]));
  const maxBytes = Math.max(1, ...(codecData?.codecs.map((c) => c.bytes) ?? [1]));

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="inline-flex rounded-lg border border-slate-200 bg-white p-1 gap-1">
          {TOOLS.map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => setTool(t.id)}
              className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors ${
                tool === t.id
                  ? 'bg-slate-900 text-white dark:bg-blue-600'
                  : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>
        <span className="text-xs font-mono text-slate-500">Python engine · local only</span>
      </div>

      {err && (
        <div className="px-3 py-2 text-xs rounded-md border border-red-200 bg-red-50 text-red-800">
          {err}
        </div>
      )}

      {tool === 'tuner' && (
        <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">Recall vs. Latency Pareto Tuner</h2>
              <p className="text-xs text-slate-500">Sweeps HNSW, RP-Forest, KD-Tree, and Flat against exact ground truth.</p>
            </div>
            <div className="flex items-center gap-2">
              <label className="text-xs text-slate-600">
                Target {Math.round(tunerTarget * 100)}%
                <input
                  type="range"
                  min={0.6}
                  max={1.0}
                  step={0.05}
                  value={tunerTarget}
                  onChange={(e) => setTunerTarget(Number(e.target.value))}
                  className="ml-2 align-middle"
                />
              </label>
              <button
                type="button"
                disabled={busy}
                onClick={() =>
                  void run(async () => {
                    const res = await collkalApi.runLabTuner(collection.name, { targetRecall: tunerTarget });
                    setTunerData(res);
                  })
                }
                className="px-3 py-1.5 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 disabled:opacity-50"
              >
                {busy ? 'Running...' : 'Run Sweep'}
              </button>
            </div>
          </div>

          {tunerData && (
            <>
              <div className="flex flex-wrap items-center gap-4 text-xs font-mono text-slate-600">
                <span>n={tunerData.vectorCount} dim={tunerData.dimension} k={tunerData.topK}</span>
                {tunerData.recommended && (
                  <span className="text-emerald-700 font-semibold">
                    Best SLA pick: {tunerData.recommended.label} ({(tunerData.recommended.recallAtK * 100).toFixed(1)}% · {tunerData.recommended.meanLatencyMs.toFixed(3)} ms)
                  </span>
                )}
              </div>
              <svg viewBox="0 0 520 190" className="w-full h-48 border border-slate-100 rounded bg-slate-50">
                <line x1="42" y1="160" x2="500" y2="160" stroke="#94a3b8" strokeWidth="1" />
                <line x1="42" y1="16" x2="42" y2="160" stroke="#94a3b8" strokeWidth="1" />
                <line
                  x1="42"
                  y1={160 - tunerData.targetRecall * 140}
                  x2="500"
                  y2={160 - tunerData.targetRecall * 140}
                  stroke="#10b981"
                  strokeDasharray="4 4"
                />
                {tunerData.points.map((p) => {
                  const x = 48 + (p.meanLatencyMs / maxLat) * 440;
                  const y = 160 - p.recallAtK * 140;
                  return (
                    <g key={p.label}>
                      <circle cx={x} cy={y} r={p.isParetoOptimal ? 5.5 : 4} fill={p.isParetoOptimal ? '#2563eb' : '#94a3b8'} />
                      <text x={x + 6} y={y + 3} fontSize="9" fill="#475569">
                        {p.label}
                      </text>
                    </g>
                  );
                })}
                <text x="270" y="182" fontSize="10" fill="#64748b" textAnchor="middle">Mean Latency (ms)</text>
                <text x="14" y="90" fontSize="10" fill="#64748b" transform="rotate(-90 14 90)" textAnchor="middle">Recall@K</text>
              </svg>
              <div className="overflow-x-auto">
                <table className="w-full text-xs font-mono">
                  <thead className="text-left text-slate-500 border-b border-slate-200">
                    <tr>
                      <th className="py-1.5">Config</th>
                      <th className="py-1.5 text-right">Recall@K</th>
                      <th className="py-1.5 text-right">Mean ms</th>
                      <th className="py-1.5 text-right">P95 ms</th>
                      <th className="py-1.5 text-right">QPS</th>
                      <th className="py-1.5 text-right">Pareto</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {tunerData.points.map((p) => (
                      <tr key={p.label}>
                        <td className="py-1.5">{p.label}</td>
                        <td className="py-1.5 text-right">{(p.recallAtK * 100).toFixed(1)}%</td>
                        <td className="py-1.5 text-right">{p.meanLatencyMs.toFixed(3)}</td>
                        <td className="py-1.5 text-right">{p.p95LatencyMs.toFixed(3)}</td>
                        <td className="py-1.5 text-right">{p.qps.toFixed(0)}</td>
                        <td className="py-1.5 text-right text-blue-600">{p.isParetoOptimal ? 'yes' : '-'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      )}

      {tool === 'codecs' && (
        <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
          <div className="flex items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">Compression Codec Comparator</h2>
              <p className="text-xs text-slate-500">Measures FP32 vs. FP16, BF16, INT4, and RVQ-2 footprint and reconstruction MSE.</p>
            </div>
            <button
              type="button"
              disabled={busy}
              onClick={() => void run(async () => setCodecData(await collkalApi.runLabCodecs(collection.name)))}
              className="px-3 py-1.5 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 disabled:opacity-50"
            >
              {busy ? 'Measuring...' : 'Compare Codecs'}
            </button>
          </div>
          {codecData && (
            <div className="space-y-3">
              <p className="text-xs font-mono text-slate-500">
                source={codecData.source} · {codecData.vectorCount} vectors · dim={codecData.dimension}
              </p>
              {codecData.codecs.map((c) => (
                <div key={c.codec} className="space-y-1">
                  <div className="flex justify-between text-xs font-mono">
                    <span className="font-semibold uppercase">{c.codec}</span>
                    <span className="text-slate-600">
                      {c.bytes} B · {c.ratio}x · -{c.savingsPct}% · MSE {c.mse.toExponential(2)}
                    </span>
                  </div>
                  <div className="h-2.5 w-full rounded bg-slate-100 overflow-hidden">
                    <div
                      className="h-full bg-blue-600 rounded"
                      style={{ width: `${Math.max(2, (c.bytes / maxBytes) * 100)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {tool === 'anomalies' && (
        <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">Vector Anomaly &amp; Outlier Inspector</h2>
              <p className="text-xs text-slate-500">Rank live points by distance/density outlier likelihood.</p>
            </div>
            <div className="flex items-center gap-2">
              <select
                value={anomMethod}
                onChange={(e) => setAnomMethod(e.target.value as typeof anomMethod)}
                className="text-xs border border-slate-300 rounded-md px-2 py-1.5 bg-white"
              >
                <option value="knn">kNN Distance</option>
                <option value="lof">Local Outlier Factor</option>
                <option value="zscore">Centroid Z-Score</option>
                <option value="mahalanobis">Mahalanobis</option>
              </select>
              <button
                type="button"
                disabled={busy}
                onClick={() =>
                  void run(async () => {
                    const thr = anomMethod === 'mahalanobis' ? 0.85 : anomMethod === 'lof' ? 1.4 : 1.5;
                    setAnomData(await collkalApi.runLabAnomalies(collection.name, { method: anomMethod, k: 4, threshold: thr }));
                  })
                }
                className="px-3 py-1.5 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 disabled:opacity-50"
              >
                {busy ? 'Scanning...' : 'Scan Points'}
              </button>
            </div>
          </div>
          {anomData && (
            <div className="overflow-x-auto">
              <p className="text-xs font-mono text-slate-500 mb-2">
                {anomData.anomalyCount} flagged / {anomData.totalPoints} scanned ({anomData.method})
              </p>
              <table className="w-full text-xs font-mono">
                <thead className="text-left text-slate-500 border-b border-slate-200">
                  <tr>
                    <th className="py-1.5">ID</th>
                    <th className="py-1.5">Title</th>
                    <th className="py-1.5 text-right">Score</th>
                    <th className="py-1.5 text-right">Flag</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {anomData.results.slice(0, 15).map((r) => (
                    <tr key={r.id}>
                      <td className="py-1.5">{r.id}</td>
                      <td className="py-1.5 font-sans text-slate-600 truncate max-w-[200px]">{r.title || r.detail}</td>
                      <td className="py-1.5 text-right">{r.score.toFixed(3)}</td>
                      <td className={`py-1.5 text-right ${r.isAnomaly ? 'text-red-600 font-semibold' : 'text-slate-400'}`}>
                        {r.isAnomaly ? 'outlier' : 'normal'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {tool === 'planner' && (
        <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">Query Planner &amp; Cache Metrics</h2>
              <p className="text-xs text-slate-500">Inspect cost-based index selection and live LRU + semantic cache hits.</p>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={busy}
                onClick={() =>
                  void run(async () =>
                    setPlanData(
                      await collkalApi.runLabPlan(collection.name, {
                        simulateVectors: simScale,
                        hasTextQuery: planText,
                        hasFilter: planFilter,
                        selectivity: planSel,
                      })
                    )
                  )
                }
                className="px-3 py-1.5 text-xs font-medium text-slate-700 border border-slate-300 rounded-md hover:bg-slate-50"
              >
                Explain Plan
              </button>
              <button
                type="button"
                disabled={busy}
                onClick={() =>
                  void run(async () =>
                    setPlanData(
                      await collkalApi.runLabPlan(collection.name, {
                        simulateVectors: simScale,
                        hasTextQuery: planText,
                        hasFilter: planFilter,
                        selectivity: planSel,
                        probeCache: true,
                      })
                    )
                  )
                }
                className="px-3 py-1.5 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700"
              >
                Probe Cache
              </button>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-xs">
            <label className="text-slate-600">
              Vectors
              <input
                type="number"
                value={simScale}
                onChange={(e) => setSimScale(Math.max(0, Number(e.target.value)))}
                className="ml-2 w-24 border border-slate-300 rounded px-2 py-1 font-mono"
              />
            </label>
            <label className="flex items-center gap-1 text-slate-600">
              <input type="checkbox" checked={planText} onChange={(e) => setPlanText(e.target.checked)} /> Text query
            </label>
            <label className="flex items-center gap-1 text-slate-600">
              <input type="checkbox" checked={planFilter} onChange={(e) => setPlanFilter(e.target.checked)} /> Filtered
            </label>
            <label className="text-slate-600">
              Selectivity {Math.round(planSel * 100)}%
              <input
                type="range"
                min={0.02}
                max={1.0}
                step={0.02}
                value={planSel}
                onChange={(e) => setPlanSel(Number(e.target.value))}
                className="ml-2 align-middle"
              />
            </label>
          </div>

          {planData && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <pre className="text-xs font-mono bg-slate-50 border border-slate-200 rounded p-3 whitespace-pre-wrap">
                {planData.plan.explainText}
              </pre>
              <div className="text-xs font-mono bg-slate-50 border border-slate-200 rounded p-3 space-y-2">
                <div>LRU Cache: {planData.cache.lru.hits} hits / {planData.cache.lru.misses} misses (rate {(planData.cache.lru.hitRate * 100).toFixed(0)}%)</div>
                <div>Semantic Cache: {planData.cache.semantic.hits} hits / {planData.cache.semantic.misses} misses ({planData.cache.semantic.size}/{planData.cache.semantic.capacity})</div>
                {planData.cache.lastProbe && (
                  <div className={planData.cache.lastProbe.status === 'hit' ? 'text-emerald-700 font-semibold' : 'text-amber-700'}>
                    Last probe: {planData.cache.lastProbe.status.toUpperCase()} ({planData.cache.lastProbe.cacheType}, {planData.cache.lastProbe.latencyMs.toFixed(3)} ms)
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      )}

      {tool === 'schema' && (
        <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">Inferred Payload Schema</h2>
              <p className="text-xs text-slate-500">
                Scans live metadata payloads using Collkal&apos;s Python schema inference engine.
              </p>
            </div>
            <button
              type="button"
              disabled={busy}
              onClick={() =>
                void run(async () => setSchemaData(await collkalApi.getCollectionSchema(collection.name)))
              }
              className="px-3 py-1.5 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 disabled:opacity-50"
            >
              {busy ? 'Inferring...' : 'Refresh Schema'}
            </button>
          </div>

          {!schemaData || schemaData.fields.length === 0 ? (
            <div className="text-xs text-slate-500 py-4">
              {schemaData
                ? `No payload fields detected across ${schemaData.totalPoints} live point(s).`
                : 'Click "Refresh Schema" to infer payload field types and coverage.'}
            </div>
          ) : (
            <div className="space-y-3">
              <p className="text-xs font-mono text-slate-500">
                {schemaData.fieldCount} field{schemaData.fieldCount === 1 ? '' : 's'} · {schemaData.totalPoints} live point{schemaData.totalPoints === 1 ? '' : 's'} · required threshold {Math.round(schemaData.requiredRatio * 100)}%
              </p>
              <div className="overflow-x-auto">
                <table className="w-full text-xs font-mono">
                  <thead className="text-left text-slate-500 border-b border-slate-200">
                    <tr>
                      <th className="py-1.5 pr-3">Field</th>
                      <th className="py-1.5 pr-3">Inferred Type</th>
                      <th className="py-1.5 pr-3">Required</th>
                      <th className="py-1.5 pr-3 text-right">Coverage</th>
                      <th className="py-1.5 pr-3">Nulls</th>
                      <th className="py-1.5">Samples</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {schemaData.fields.map((f) => (
                      <tr key={f.name}>
                        <td className="py-2 pr-3 font-semibold text-slate-900">{f.name}</td>
                        <td className="py-2 pr-3 text-blue-700">
                          {f.type}
                          {f.observedTypes.length > 1 && (
                            <span className="text-slate-400"> ({f.observedTypes.join('|')})</span>
                          )}
                        </td>
                        <td className={`py-2 pr-3 ${f.required ? 'text-emerald-700 font-semibold' : 'text-slate-500'}`}>
                          {f.required ? 'required' : 'optional'}
                        </td>
                        <td className="py-2 pr-3 text-right tabular-nums">
                          {f.coveragePct.toFixed(1)}% ({f.presentCount}/{schemaData.totalPoints})
                        </td>
                        <td className="py-2 pr-3 text-slate-500">{f.hasNulls ? 'yes' : 'no'}</td>
                        <td className="py-2 font-sans text-slate-600 truncate max-w-[260px]">
                          {f.sampleValues.join(' · ') || '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}

      {tool === 'versions' && (
        <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
          <div className="flex flex-wrap items-end gap-2">
            <input
              type="text"
              value={commitMsg}
              onChange={(e) => setCommitMsg(e.target.value)}
              placeholder="Commit message"
              className="text-xs border border-slate-300 rounded px-2.5 py-1.5 flex-1 min-w-[160px]"
            />
            <input
              type="text"
              value={commitTag}
              onChange={(e) => setCommitTag(e.target.value)}
              placeholder="Tag (optional)"
              className="text-xs border border-slate-300 rounded px-2.5 py-1.5 w-32 font-mono"
            />
            <button
              type="button"
              disabled={busy}
              onClick={() =>
                void run(async () => {
                  const res = await collkalApi.commitLabVersion(collection.name, commitMsg, commitTag || undefined);
                  setVersions(res.history);
                  setToRef(res.committed);
                  setFromRef(res.history.commits[1]?.versionId ?? res.committed);
                  setCommitTag('');
                })
              }
              className="px-3 py-1.5 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700"
            >
              Commit Version
            </button>
          </div>

          {versions && versions.commits.length >= 1 && (
            <>
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <select value={fromRef} onChange={(e) => setFromRef(e.target.value)} className="border border-slate-300 rounded px-2 py-1 font-mono bg-white">
                  {versions.commits.map((c) => <option key={c.versionId} value={c.versionId}>{c.versionId}</option>)}
                </select>
                <span>→</span>
                <select value={toRef} onChange={(e) => setToRef(e.target.value)} className="border border-slate-300 rounded px-2 py-1 font-mono bg-white">
                  {versions.commits.map((c) => <option key={c.versionId} value={c.versionId}>{c.versionId}</option>)}
                </select>
                <button
                  type="button"
                  disabled={busy || !fromRef || !toRef}
                  onClick={() => void run(async () => setDiff(await collkalApi.diffLabVersions(collection.name, fromRef, toRef)))}
                  className="px-2.5 py-1 border border-slate-300 rounded hover:bg-slate-50"
                >
                  Diff
                </button>
              </div>
              {diff && (
                <div className="text-xs font-mono bg-slate-50 border border-slate-200 rounded p-2.5">
                  +{diff.added.length} added · ~{diff.updated.length} updated · -{diff.deleted.length} deleted
                </div>
              )}
              <div className="divide-y divide-slate-100 text-xs">
                {versions.commits.map((c) => (
                  <div key={c.versionId} className="py-2 flex items-center justify-between gap-3">
                    <div className="min-w-0">
                      <span className="font-mono font-semibold">{c.versionId}</span>
                      {c.tags.map((t) => (
                        <span key={t} className="ml-2 text-blue-600 font-mono">#{t}</span>
                      ))}
                      <span className="ml-2 text-slate-500">{c.message} ({c.pointCount} pts)</span>
                    </div>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() =>
                        void run(async () => {
                          const res = await collkalApi.rollbackLabVersion(collection.name, c.versionId);
                          setVersions(res.history);
                          onRolledBack(res.state, res.points, `Rolled back "${collection.name}" to ${res.rolledBackTo}.`);
                        })
                      }
                      className="px-2.5 py-1 text-xs border border-slate-300 rounded hover:bg-slate-50 shrink-0"
                    >
                      Rollback
                    </button>
                  </div>
                ))}
              </div>
            </>
          )}
        </div>
      )}
    </div>
  );
}
