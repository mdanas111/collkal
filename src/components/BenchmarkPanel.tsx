import { FormEvent, useEffect, useState } from 'react';
import { Cpu, Gauge, Zap } from 'lucide-react';
import { collkalApi } from '../api';
import {
  GpuBatchBenchmarkResult,
  probeWebGPU,
  runGpuBatchBenchmark,
  WebGPUCapability,
} from '../engine/gpu';
import { DistanceMetric, ServerComputeCapabilities } from '../shared/types';
import { BenchmarkHistoryEntry, LatencyTrendChart } from './LatencyTrendChart';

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
  const [history, setHistory] = useState<BenchmarkHistoryEntry[]>([]);
  const [nextRunNumber, setNextRunNumber] = useState(1);

  // GPU Acceleration state (real browser WebGPU + real server capabilities)
  const [webgpu, setWebgpu] = useState<WebGPUCapability | null>(null);
  const [serverCaps, setServerCaps] = useState<ServerComputeCapabilities | null>(null);
  const [gpuCount, setGpuCount] = useState('25000');
  const [gpuDim, setGpuDim] = useState('128');
  const [gpuMetric, setGpuMetric] = useState<DistanceMetric>('cosine');
  const [gpuRunning, setGpuRunning] = useState(false);
  const [gpuResult, setGpuResult] = useState<GpuBatchBenchmarkResult | null>(null);

  useEffect(() => {
    void probeWebGPU().then(setWebgpu);
    void collkalApi
      .getComputeCapabilities()
      .then(setServerCaps)
      .catch(() => setServerCaps(null));
    void collkalApi
      .getBenchmarkHistory()
      .then((res) => {
        setHistory(res.history);
        setNextRunNumber(res.nextRunNumber);
      })
      .catch(() => {
        // Keep empty local state if history endpoint is temporarily unreachable
      });
  }, []);

  const handleRunGpuBenchmark = async (e: FormEvent) => {
    e.preventDefault();
    setGpuRunning(true);
    try {
      const res = await runGpuBatchBenchmark({
        vectorCount: Number.parseInt(gpuCount, 10) || 25000,
        dimension: Number.parseInt(gpuDim, 10) || 128,
        metric: gpuMetric,
      });
      setGpuResult(res);
    } finally {
      setGpuRunning(false);
    }
  };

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
      const entry: BenchmarkHistoryEntry = {
        ...res,
        runNumber: res.runNumber ?? nextRunNumber,
        timestamp:
          res.timestamp ??
          new Date().toLocaleTimeString([], {
            hour12: false,
            hour: '2-digit',
            minute: '2-digit',
            second: '2-digit',
          }),
      };
      setNextRunNumber((n) => Math.max(n + 1, entry.runNumber + 1));
      setHistory((prev) => [entry, ...prev].slice(0, 30));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  };

  const handleClearHistory = async () => {
    setError(null);
    try {
      await collkalApi.clearBenchmarkHistory();
      setHistory([]);
      setNextRunNumber(1);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleExportHistory = () => {
    const payload = {
      format: 'collkal-benchmark-history-v1',
      exportedAt: new Date().toISOString(),
      runCount: history.length,
      runs: history,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'collkal-benchmark-history.json';
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      {/* GPU Acceleration & Compute Backends */}
      <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
              <Zap className="w-4 h-4 text-blue-600" />
              GPU Acceleration (WebGPU, CUDA &amp; MPS)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Real hardware probing for browser WebGPU WGSL compute shaders, C++20 CUDA kernels, and Python CUDA/MPS/NumPy backends with automatic CPU fallback.
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="p-3.5 rounded-md border border-slate-200 bg-slate-50 space-y-1.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-semibold text-slate-800 flex items-center gap-1.5">
                <Zap className="w-3.5 h-3.5 text-blue-600" />
                Browser WebGPU (WGSL Shaders)
              </span>
              <span
                className={`text-[11px] font-mono font-medium ${
                  webgpu?.available ? 'text-emerald-700' : 'text-amber-700'
                }`}
              >
                {webgpu === null ? 'probing...' : webgpu.available ? 'active' : 'cpu fallback'}
              </span>
            </div>
            <div className="text-xs font-mono text-slate-700">
              {webgpu ? `${webgpu.vendor} · ${webgpu.architecture}` : 'Checking navigator.gpu...'} 
            </div>
            <div className="text-[11px] text-slate-500">
              {webgpu?.available
                ? `Max buffer: ${webgpu.maxBufferMB} MB · Storage binding: ${webgpu.maxStorageBindingMB} MB · Max workgroups: ${webgpu.maxWorkgroups.toLocaleString()}`
                : webgpu?.reason ?? webgpu?.description ?? ''}
            </div>
          </div>

          <div className="p-3.5 rounded-md border border-slate-200 bg-slate-50 space-y-1.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-semibold text-slate-800 flex items-center gap-1.5">
                <Cpu className="w-3.5 h-3.5 text-slate-600" />
                Server &amp; Native Backends (CUDA / Python)
              </span>
              <span
                className={`text-[11px] font-mono font-medium ${
                  serverCaps?.pythonGpuAvailable || serverCaps?.cudaCompilerAvailable
                    ? 'text-emerald-700'
                    : 'text-slate-600'
                }`}
              >
                {serverCaps === null
                  ? 'probing...'
                  : serverCaps.pythonGpuAvailable
                    ? serverCaps.pythonBackend
                    : serverCaps.cudaCompilerAvailable
                      ? 'cuda nvcc'
                      : serverCaps.pythonBackend}
              </span>
            </div>
            <div className="text-xs font-mono text-slate-700 truncate">
              {serverCaps
                ? `${serverCaps.cpuCores} cores · ${serverCaps.cpuModel}`
                : 'Inspecting server compute runtime...'}
            </div>
            <div className="text-[11px] text-slate-500">
              {serverCaps
                ? `C++ CUDA (nvcc): ${serverCaps.cudaCompilerAvailable ? 'available' : 'not installed'} · Python: ${serverCaps.pythonDeviceName}`
                : ''}
            </div>
          </div>
        </div>

        <form
          onSubmit={handleRunGpuBenchmark}
          className="pt-3 border-t border-slate-100 flex flex-wrap items-end gap-3"
        >
          <div>
            <label htmlFor="gpu-count" className="block text-[11px] font-medium text-slate-600 mb-1">
              Batch Vectors
            </label>
            <input
              id="gpu-count"
              type="number"
              min={256}
              max={200000}
              value={gpuCount}
              onChange={(e) => setGpuCount(e.target.value)}
              className="w-28 px-2.5 py-1.5 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded-md"
            />
          </div>
          <div>
            <label htmlFor="gpu-dim" className="block text-[11px] font-medium text-slate-600 mb-1">
              Dimension
            </label>
            <input
              id="gpu-dim"
              type="number"
              min={4}
              max={1024}
              value={gpuDim}
              onChange={(e) => setGpuDim(e.target.value)}
              className="w-24 px-2.5 py-1.5 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded-md"
            />
          </div>
          <div>
            <label htmlFor="gpu-metric" className="block text-[11px] font-medium text-slate-600 mb-1">
              Metric
            </label>
            <select
              id="gpu-metric"
              value={gpuMetric}
              onChange={(e) => setGpuMetric(e.target.value as DistanceMetric)}
              className="px-2.5 py-1.5 text-xs bg-white border border-slate-300 rounded-md"
            >
              <option value="cosine">cosine</option>
              <option value="l2">l2</option>
              <option value="l2Squared">l2Squared</option>
              <option value="innerProduct">innerProduct</option>
            </select>
          </div>
          <button
            type="submit"
            disabled={gpuRunning}
            className="inline-flex items-center gap-2 px-4 py-1.5 text-xs font-medium text-white bg-slate-900 rounded-md hover:bg-slate-800 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
          >
            <Zap className="w-3.5 h-3.5" />
            {gpuRunning ? 'Running WGSL Shader...' : 'Run WebGPU vs CPU Scan'}
          </button>
        </form>

        {gpuResult && (
          <div className="pt-3 border-t border-slate-100 grid grid-cols-2 lg:grid-cols-4 gap-4 text-xs">
            <div>
              <div className="text-slate-500">Backend Executed</div>
              <div className="font-mono font-semibold text-slate-900 mt-0.5">
                {gpuResult.backendUsed}
              </div>
              <div className="text-[11px] text-slate-500 truncate">{gpuResult.adapterName}</div>
            </div>
            <div>
              <div className="text-slate-500">GPU Total / CPU Exact</div>
              <div className="font-mono font-semibold tabular-nums text-slate-900 mt-0.5">
                {gpuResult.gpuTotalMs} ms / {gpuResult.cpuMs} ms
              </div>
              <div className="text-[11px] text-slate-500 font-mono tabular-nums">
                upload={gpuResult.gpuUploadMs}ms · exec={gpuResult.gpuComputeAndReadMs}ms
              </div>
            </div>
            <div>
              <div className="text-slate-500">Speedup</div>
              <div className="font-mono font-semibold tabular-nums text-blue-700 mt-0.5">
                {gpuResult.speedup}×
              </div>
              <div className="text-[11px] text-slate-500">
                {gpuResult.vectorCount.toLocaleString()} × {gpuResult.dimension}D
              </div>
            </div>
            <div>
              <div className="text-slate-500">Max Float32 Error</div>
              <div className="font-mono font-semibold tabular-nums text-emerald-700 mt-0.5">
                {gpuResult.maxAbsDiff}
              </div>
              <div className="text-[11px] text-slate-500 font-mono tabular-nums">
                top=#{gpuResult.topIndex} (d={gpuResult.topDistance})
              </div>
            </div>
            {gpuResult.fallbackReason && (
              <div className="col-span-full text-[11px] text-amber-800 bg-amber-50 border border-amber-200 rounded px-3 py-1.5">
                {gpuResult.fallbackReason}
              </div>
            )}
          </div>
        )}
      </div>

      <form
        onSubmit={handleRun}
        className="bg-white border border-slate-200 rounded-lg p-5 space-y-4"
      >
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Python CPU Benchmark: Exact Flat vs. HNSW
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
            {running ? 'Running on Python...' : 'Run Benchmark'}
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
                {latest.config.metric} · {latest.nodeVersion}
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
              <div className="text-xs text-slate-500">HNSW Avg</div>
              <div className="text-2xl font-semibold font-mono tabular-nums text-slate-900 mt-0.5">
                {latest.hnswAvgMs} ms
              </div>
              <div className="text-[11px] text-slate-500 font-mono tabular-nums">
                p50={latest.hnswP50Ms} · p95={latest.hnswP95Ms} · p99={latest.hnswP99Ms} ms
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Flat Exact Avg</div>
              <div className="text-2xl font-semibold font-mono tabular-nums text-slate-900 mt-0.5">
                {latest.flatAvgMs} ms
              </div>
              <div className="text-[11px] text-slate-500 font-mono tabular-nums">
                p50={latest.flatP50Ms} · p95={latest.flatP95Ms} · p99={latest.flatP99Ms} ms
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
          Flat scanning against HNSW approximate graph search on the Python server.
        </div>
      )}

      {history.length > 0 && (
        <LatencyTrendChart
          history={history}
          onClear={() => void handleClearHistory()}
          onExportJson={handleExportHistory}
        />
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
                  <th className="py-2 px-4">Run</th>
                  <th className="py-2 px-4">Dataset</th>
                  <th className="py-2 px-4">HNSW Params</th>
                  <th className="py-2 px-4 text-right">HNSW p50 / p95 / p99</th>
                  <th className="py-2 px-4 text-right">Flat Avg</th>
                  <th className="py-2 px-4 text-right">Speedup</th>
                  <th className="py-2 px-4 text-right">Recall@K</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 tabular-nums">
                {history.map((run) => (
                  <tr key={run.runNumber} className="hover:bg-slate-50">
                    <td className="py-2 px-4 text-slate-500 whitespace-nowrap">
                      #{run.runNumber} <span className="text-[10px]">{run.timestamp}</span>
                    </td>
                    <td className="py-2 px-4 text-slate-800 whitespace-nowrap">
                      {run.config.vectorCount} × {run.config.dimension}D ({run.config.metric})
                    </td>
                    <td className="py-2 px-4 text-slate-600 whitespace-nowrap">
                      M={run.config.m}, efC={run.config.efConstruction}, efS={run.config.efSearch}
                    </td>
                    <td className="py-2 px-4 text-right text-blue-700 whitespace-nowrap">
                      {run.hnswP50Ms} / {run.hnswP95Ms} / {run.hnswP99Ms} ms
                    </td>
                    <td className="py-2 px-4 text-right text-slate-700 whitespace-nowrap">
                      {run.flatAvgMs} ms
                    </td>
                    <td className="py-2 px-4 text-right font-semibold text-slate-900 whitespace-nowrap">
                      {run.speedup}×
                    </td>
                    <td className="py-2 px-4 text-right font-semibold text-emerald-700 whitespace-nowrap">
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
