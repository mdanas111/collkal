import { useMemo, useState } from 'react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Activity, Download, Trash2 } from 'lucide-react';
import { BenchmarkResult } from '../shared/types';

export interface BenchmarkHistoryEntry extends BenchmarkResult {
  runNumber: number;
  timestamp: string;
  recordedAt?: string;
}

interface LatencyTrendChartProps {
  history: BenchmarkHistoryEntry[];
  onClear?: () => void;
  onExportJson?: () => void;
}

type IndexView = 'hnsw' | 'flat' | 'both';

interface TooltipPayloadItem {
  dataKey?: string;
  name?: string;
  value?: number;
  color?: string;
  payload?: {
    runLabel: string;
    timestamp: string;
    summary: string;
    params: string;
    hnswP50Ms: number;
    hnswP95Ms: number;
    hnswP99Ms: number;
    flatP50Ms: number;
    flatP95Ms: number;
    flatP99Ms: number;
  };
}

function LatencyTooltip({
  active,
  payload,
}: {
  active?: boolean;
  payload?: TooltipPayloadItem[];
}) {
  if (!active || !payload || payload.length === 0) return null;
  const point = payload[0]?.payload;
  if (!point) return null;

  return (
    <div className="rounded-md border border-slate-200 dark:border-slate-700 bg-white/95 dark:bg-slate-900/95 shadow-sm px-3 py-2 text-[11px] font-mono space-y-1.5 backdrop-blur-xs">
      <div className="flex items-center justify-between gap-4 border-b border-slate-100 dark:border-slate-800 pb-1">
        <span className="font-semibold text-slate-900 dark:text-slate-100">{point.runLabel}</span>
        <span className="text-slate-500 dark:text-slate-400">{point.timestamp}</span>
      </div>
      <div className="text-[10px] text-slate-500 dark:text-slate-400">
        {point.summary} · {point.params}
      </div>
      <div className="space-y-0.5 tabular-nums">
        {payload.map((entry) => (
          <div key={String(entry.dataKey)} className="flex items-center justify-between gap-4">
            <span className="inline-flex items-center gap-1.5 text-slate-700 dark:text-slate-300">
              <span
                className="w-2 h-2 rounded-full shrink-0"
                style={{ backgroundColor: entry.color ?? '#2563eb' }}
              />
              {entry.name}
            </span>
            <span className="font-semibold text-slate-900 dark:text-slate-100">
              {typeof entry.value === 'number' ? `${entry.value.toFixed(3)} ms` : '—'}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

export function LatencyTrendChart({ history, onClear, onExportJson }: LatencyTrendChartProps) {
  const [view, setView] = useState<IndexView>('hnsw');

  const chartData = useMemo(() => {
    // History is stored newest-first; render chronologically left-to-right
    return [...history].reverse().map((run) => ({
      runLabel: `#${run.runNumber}`,
      timestamp: run.timestamp,
      summary: `${run.config.vectorCount.toLocaleString()}×${run.config.dimension}D ${run.config.metric}`,
      params: `M=${run.config.m} efS=${run.config.efSearch}`,
      hnswP50Ms: run.hnswP50Ms,
      hnswP95Ms: run.hnswP95Ms,
      hnswP99Ms: run.hnswP99Ms,
      flatP50Ms: run.flatP50Ms,
      flatP95Ms: run.flatP95Ms,
      flatP99Ms: run.flatP99Ms,
    }));
  }, [history]);

  const isSingleRun = chartData.length === 1;

  return (
    <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-5 space-y-4 min-w-0">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="min-w-0">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-2">
            <Activity className="w-4 h-4 text-blue-600 shrink-0" />
            Query Latency Over Runs (p50 / p95 / p99)
          </h3>
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
            {isSingleRun
              ? 'Run another benchmark to track latency trends across successive runs.'
              : `Tracking ${chartData.length} successive benchmark runs in milliseconds (lower is faster).`}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex items-center p-0.5 bg-slate-100 dark:bg-slate-800 rounded-md">
            {(
              [
                { id: 'hnsw', label: 'HNSW' },
                { id: 'flat', label: 'Flat Exact' },
                { id: 'both', label: 'Both' },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => setView(opt.id)}
                className={`px-2.5 py-1 text-[11px] font-medium rounded transition-colors whitespace-nowrap ${
                  view === opt.id
                    ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 shadow-xs'
                    : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
          {onExportJson && history.length > 0 && (
            <button
              type="button"
              onClick={onExportJson}
              className="inline-flex items-center gap-1 px-2 py-1 text-[11px] text-slate-600 hover:text-blue-700 dark:text-slate-300 dark:hover:text-blue-400 transition-colors"
              aria-label="Export benchmark history as JSON"
            >
              <Download className="w-3.5 h-3.5" />
              Export JSON
            </button>
          )}
          {onClear && history.length > 0 && (
            <button
              type="button"
              onClick={onClear}
              className="inline-flex items-center gap-1 px-2 py-1 text-[11px] text-slate-500 hover:text-red-600 dark:text-slate-400 dark:hover:text-red-400 transition-colors"
              aria-label="Clear benchmark run history"
            >
              <Trash2 className="w-3.5 h-3.5" />
              Clear
            </button>
          )}
        </div>
      </div>

      <div className="w-full min-w-0 h-[250px] sm:h-[290px]">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={chartData} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#94a3b8" strokeOpacity={0.22} />
            <XAxis
              dataKey="runLabel"
              tick={{ fontSize: 11, fill: '#64748b', fontFamily: 'JetBrains Mono, monospace' }}
              tickLine={{ stroke: '#cbd5e1' }}
              axisLine={{ stroke: '#cbd5e1' }}
            />
            <YAxis
              tick={{ fontSize: 11, fill: '#64748b', fontFamily: 'JetBrains Mono, monospace' }}
              tickLine={{ stroke: '#cbd5e1' }}
              axisLine={{ stroke: '#cbd5e1' }}
              tickFormatter={(v: number) => `${v}`}
              width={48}
              label={{
                value: 'ms',
                angle: -90,
                position: 'insideLeft',
                offset: 10,
                style: { fontSize: 10, fill: '#64748b', fontFamily: 'JetBrains Mono, monospace' },
              }}
            />
            <Tooltip content={<LatencyTooltip />} />
            <Legend
              wrapperStyle={{
                fontSize: '11px',
                fontFamily: 'JetBrains Mono, monospace',
                paddingTop: '8px',
              }}
            />

            {(view === 'hnsw' || view === 'both') && (
              <>
                <Line
                  type="monotone"
                  dataKey="hnswP50Ms"
                  name="HNSW p50"
                  stroke="#059669"
                  strokeWidth={2}
                  dot={{ r: isSingleRun ? 5 : 3.5 }}
                  activeDot={{ r: 5.5 }}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="hnswP95Ms"
                  name="HNSW p95"
                  stroke="#2563eb"
                  strokeWidth={2}
                  dot={{ r: isSingleRun ? 5 : 3.5 }}
                  activeDot={{ r: 5.5 }}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="hnswP99Ms"
                  name="HNSW p99"
                  stroke="#d97706"
                  strokeWidth={2}
                  dot={{ r: isSingleRun ? 5 : 3.5 }}
                  activeDot={{ r: 5.5 }}
                  isAnimationActive={false}
                />
              </>
            )}

            {(view === 'flat' || view === 'both') && (
              <>
                <Line
                  type="monotone"
                  dataKey="flatP50Ms"
                  name="Flat p50"
                  stroke="#64748b"
                  strokeWidth={view === 'both' ? 1.6 : 2}
                  strokeDasharray={view === 'both' ? '4 4' : undefined}
                  dot={{ r: isSingleRun ? 5 : 3 }}
                  activeDot={{ r: 5 }}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="flatP95Ms"
                  name="Flat p95"
                  stroke="#475569"
                  strokeWidth={view === 'both' ? 1.6 : 2}
                  strokeDasharray={view === 'both' ? '6 3' : undefined}
                  dot={{ r: isSingleRun ? 5 : 3 }}
                  activeDot={{ r: 5 }}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="flatP99Ms"
                  name="Flat p99"
                  stroke="#dc2626"
                  strokeWidth={view === 'both' ? 1.6 : 2}
                  strokeDasharray={view === 'both' ? '3 3' : undefined}
                  dot={{ r: isSingleRun ? 5 : 3 }}
                  activeDot={{ r: 5 }}
                  isAnimationActive={false}
                />
              </>
            )}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
