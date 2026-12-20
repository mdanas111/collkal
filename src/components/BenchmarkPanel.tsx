import { FormEvent, useState } from 'react';
import { Gauge } from 'lucide-react';
import { collkalApi } from '../api';
import { BenchmarkResult, DistanceMetric } from '../shared/types';

export function BenchmarkPanel() {
  const [vectorCount, setVectorCount] = useState('2000');
  const [dimension, setDimension] = useState('64');
  const [queries, setQueries] = useState('30');
  const [k, setK] = useState('10');
  const [metric, setMetric] = useState<DistanceMetric>('cosine');
  const [m, setM] = useState('16');
  const [efConstruction, setEfConstruction] = useState('100');
  const [efSearch, setEfSearch] = useState('48');

  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<BenchmarkResult[]>([]);

  const latest = history[0] ?? null;

  const handleRun = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setRunning(true);
    try {
      const res = await collkalApi.runBenchmark({
        vectorCount: Number.parseInt(vectorCount, 10) || 2000,
        dimension: Number.parseInt(dimension, 10) || 64,
        queries: Number.parseInt(queries, 10) || 30,
        k: Number.parseInt(k, 10) || 10,
        metric,
        m: Number.parseInt(m, 10) || 16,
        efConstruction: Number.parseInt(efConstruction, 10) || 100,
        efSearch: Number.parseInt(efSearch, 10) || 48,
      });
      setHistory((prev) => [res, ...prev].slice(0, 8));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-6">
      <form
        onSubmit={handleRun}
        className="bg-white border border-slate-200 rounded-lg p-5 space-y-4"
      >
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Node.js CPU Benchmark: Exact Flat vs. HNSW
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Measures real server-side Float32 scan latency, HNSW graph traversal throughput, and exact Recall@K against brute-force ground truth.
            </p>
          </div>
          <button
            type="submit"
            disabled={running}
            className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
          >
            <Gauge className="w-4 h-4" />
            {running ? 'Running on Node.js...' : 'Run Benchmark'}
          </button>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-3">
          <div>
            <label htmlFor="bm-count" className="block text-[11px] font-medium text-slate-600 mb-1">
              Vectors
            </label>
            <input
              id="bm-count"
              type="number"
              min={50}
              max={5000}
              value={vectorCount}
              onChange={(e) => setVectorCount(e.target.value)}
              className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded-md"
            />
          </div>
          <div>
            <label htmlFor="bm-dim" className="block text-[11px] font-medium text-slate-600 mb-1">
              Dimension
            </label>
            <input
              id="bm-dim"
              type="number"
              min={4}
              max={256}
              value={dimension}
              onChange={(e) => setDimension(e.target.value)}
              className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded-md"
            />
          </div>
          <div>
            <label htmlFor="bm-metric" className="block text-[11px] font-medium text-slate-600 mb-1">
              Metric
            </label>
            <select
              id="bm-metric"
              value={metric}
              onChange={(e) => setMetric(e.target.value as DistanceMetric)}
              className="w-full px-2 py-1.5 text-xs bg-white border border-slate-300 rounded-md"
            >
              <option value="cosine">cosine</option>
              <option value="l2">l2</option>
              <option value="l2Squared">l2Squared</option>
              <option value="innerProduct">innerProduct</option>
            </select>
          </div>
          <div>
            <label htmlFor="bm-q" className="block text-[11px] font-medium text-slate-600 mb-1">
              Queries
            </label>
            <input
              id="bm-q"
              type="number"
              min={5}
              max={100}
              value={queries}
              onChange={(e) => setQueries(e.target.value)}
              className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded-md"
            />
          </div>
          <div>
            <label htmlFor="bm-k" className="block text-[11px] font-medium text-slate-600 mb-1">
              Top-K
            </label>
            <input
              id="bm-k"
              type="number"
              min={1}
              max={50}
              value={k}
              onChange={(e) => setK(e.target.value)}
              className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded-md"
            />
          </div>
          <div>
            <label htmlFor="bm-m" className="block text-[11px] font-medium text-slate-600 mb-1">
              HNSW M
            </label>
            <input
              id="bm-m"
              type="number"
              min={4}
              max={64}
              value={m}
              onChange={(e) => setM(e.target.value)}
              className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded-md"
            />
          </div>
          <div>
            <label htmlFor="bm-efc" className="block text-[11px] font-medium text-slate-600 mb-1">
              efConstruct
            </label>
            <input
              id="bm-efc"
              type="number"
              min={16}
              max={512}
              value={efConstruction}
              onChange={(e) => setEfConstruction(e.target.value)}
              className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded-md"
            />
          </div>
          <div>
            <label htmlFor="bm-efs" className="block text-[11px] font-medium text-slate-600 mb-1">
              efSearch
            </label>
            <input
              id="bm-efs"
              type="number"
              min={8}
              max={512}
              value={efSearch}
              onChange={(e) => setEfSearch(e.target.value)}
              className="w-full px-2.5 py-1.5 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded-md"
            />
          </div>
        </div>

        {error && (
          <div className="px-3 py-2 text-xs text-red-800 bg-red-50 border border-red-200 rounded-md">
            {error}
          </div>
        )}
      </form>

      {latest ? (
        <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-5">
          <div className="flex flex-wrap items-baseline justify-between gap-4">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">Latest Benchmark Results</h3>
              <p className="text-xs text-slate-500 font-mono tabular-nums mt-0.5">
                {latest.config.vectorCount.toLocaleString()} vectors × {latest.config.dimension}D ·{' '}
                {latest.config.metric} · Node {latest.nodeVersion}
              </p>
            </div>
            <div className="text-xs font-mono text-slate-600 tabular-nums">
              HNSW build: {latest.hnswBuildMs} ms · Est. memory: {latest.memoryEstimateKB} KB
            </div>
          </div>

          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 pt-3 border-t border-slate-100">
            <div>
              <div className="text-xs text-slate-500">Recall@{latest.config.k}</div>
              <div className="text-2xl font-semibold font-mono tabular-nums text-emerald-700 mt-0.5">
                {latest.recallAtK.toFixed(1)}%
              </div>
              <div className="text-xs text-slate-500">vs exact Flat ground truth</div>
            </div>
            <div>
              <div className="text-xs text-slate-500">HNSW Speedup</div>
              <div className="text-2xl font-semibold font-mono tabular-nums text-blue-700 mt-0.5">
                {latest.speedup}×
              </div>
              <div className="text-xs text-slate-500">average query latency ratio</div>
            </div>
            <div>
              <div className="text-xs text-slate-500">HNSW Avg / P95</div>
              <div className="text-2xl font-semibold font-mono tabular-nums text-slate-900 mt-0.5">
                {latest.hnswAvgMs} ms
              </div>
              <div className="text-xs text-slate-500 font-mono tabular-nums">
                p95={latest.hnswP95Ms} ms · {latest.hnswQps.toLocaleString()} QPS
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Flat Exact Avg / P95</div>
              <div className="text-2xl font-semibold font-mono tabular-nums text-slate-900 mt-0.5">
                {latest.flatAvgMs} ms
              </div>
              <div className="text-xs text-slate-500 font-mono tabular-nums">
                p95={latest.flatP95Ms} ms · {latest.flatQps.toLocaleString()} QPS
              </div>
            </div>
          </div>

          {/* Latency visual comparison bar */}
          <div className="space-y-2.5 pt-3 border-t border-slate-100">
            <div className="text-xs font-medium text-slate-700">Average Query Latency Comparison</div>
            <div className="space-y-2">
              <div className="flex items-center gap-3 text-xs font-mono">
                <span className="w-24 text-slate-600 shrink-0">Flat Exact</span>
                <div className="flex-1 bg-slate-100 rounded h-5 overflow-hidden">
                  <div
                    className="bg-slate-600 h-full rounded"
                    style={{
                      width: `${Math.min(
                        100,
                        (latest.flatAvgMs / Math.max(latest.flatAvgMs, latest.hnswAvgMs, 0.001)) * 100
                      )}%`,
                    }}
                  />
                </div>
                <span className="w-20 text-right tabular-nums text-slate-900">
                  {latest.flatAvgMs} ms
                </span>
              </div>
              <div className="flex items-center gap-3 text-xs font-mono">
                <span className="w-24 text-blue-700 font-medium shrink-0">HNSW Graph</span>
                <div className="flex-1 bg-slate-100 rounded h-5 overflow-hidden">
                  <div
                    className="bg-blue-600 h-full rounded"
                    style={{
                      width: `${Math.max(
                        4,
                        Math.min(
                          100,
                          (latest.hnswAvgMs / Math.max(latest.flatAvgMs, latest.hnswAvgMs, 0.001)) *
                            100
                        )
                      )}%`,
                    }}
                  />
                </div>
                <span className="w-20 text-right tabular-nums text-blue-700 font-medium">
                  {latest.hnswAvgMs} ms
                </span>
              </div>
            </div>
          </div>
        </div>
      ) : (
        <div className="bg-white border border-slate-200 rounded-lg p-10 text-center text-sm text-slate-500">
          Configure dataset parameters above and click &ldquo;Run Benchmark&rdquo; to compare exact
          Flat scanning against HNSW approximate graph search on the Node.js server.
        </div>
      )}

      {history.length > 1 && (
        <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-5 py-3 border-b border-slate-200 text-sm font-semibold text-slate-900">
            Run History
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs font-mono">
              <thead>
                <tr className="border-b border-slate-200 bg-slate-50 text-slate-500">
                  <th className="py-2 px-4">Dataset</th>
                  <th className="py-2 px-4">HNSW Params</th>
                  <th className="py-2 px-4 text-right">Flat Avg</th>
                  <th className="py-2 px-4 text-right">HNSW Avg</th>
                  <th className="py-2 px-4 text-right">Speedup</th>
                  <th className="py-2 px-4 text-right">Recall@K</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 tabular-nums">
                {history.map((run, idx) => (
                  <tr key={idx} className="hover:bg-slate-50">
                    <td className="py-2 px-4 text-slate-800">
                      {run.config.vectorCount} × {run.config.dimension}D ({run.config.metric})
                    </td>
                    <td className="py-2 px-4 text-slate-600">
                      M={run.config.m}, efC={run.config.efConstruction}, efS={run.config.efSearch}
                    </td>
                    <td className="py-2 px-4 text-right text-slate-700">{run.flatAvgMs} ms</td>
                    <td className="py-2 px-4 text-right text-blue-700">{run.hnswAvgMs} ms</td>
                    <td className="py-2 px-4 text-right font-semibold text-slate-900">
                      {run.speedup}×
                    </td>
                    <td className="py-2 px-4 text-right font-semibold text-emerald-700">
                      {run.recallAtK.toFixed(1)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
