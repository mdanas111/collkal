import { FormEvent, useEffect, useMemo, useState } from 'react';
import { Filter, Plus, Search, X } from 'lucide-react';
import { collkalApi } from '../api';
import {
  CollectionSnapshot,
  FilterCondition,
  FilterOperator,
  LivePointInspection,
  MetadataFilter,
  payloadToPlain,
  SearchMode,
  SearchResponse,
} from '../shared/types';
import { HnswGraphPanel } from './HnswGraphPanel';
import { VectorScatterPlot } from './VectorScatterPlot';

interface SearchPanelProps {
  collection: CollectionSnapshot;
  points: LivePointInspection[];
  version: number;
}

function defaultVectorForDimension(dim: number): string {
  if (dim === 3) return '1, 0.05, 0';
  return Array.from({ length: dim }, (_, i) => (i === 0 ? '1' : '0')).join(', ');
}

export function SearchPanel({ collection, points, version }: SearchPanelProps) {
  const isSemanticDefault = collection.config.dimension >= 16;
  const [queryMode, setQueryMode] = useState<'text' | 'vector'>(
    isSemanticDefault ? 'text' : 'vector'
  );
  const [textQuery, setTextQuery] = useState(
    'write ahead log crash recovery and crc32 checksums'
  );
  const [vectorText, setVectorText] = useState(() =>
    defaultVectorForDimension(collection.config.dimension)
  );
  const [kValue, setKValue] = useState('5');
  const [efValue, setEfValue] = useState(String(collection.config.hnsw?.efSearch ?? 48));
  const [withPayload, setWithPayload] = useState(true);
  const [withVector, setWithVector] = useState(false);
  const [searchMode, setSearchMode] = useState<SearchMode>(isSemanticDefault ? 'hybrid' : 'vector');
  const [vizTab, setVizTab] = useState<'scatter' | 'graph'>('scatter');

  // Metadata filter builder state
  const [combinator, setCombinator] = useState<'and' | 'or'>('and');
  const [conditions, setConditions] = useState<FilterCondition[]>([]);

  const [response, setResponse] = useState<(SearchResponse & { queryVector: number[] }) | null>(
    null
  );
  const [searching, setSearching] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const semantic = collection.config.dimension >= 16;
    setQueryMode(semantic ? 'text' : 'vector');
    setVectorText(defaultVectorForDimension(collection.config.dimension));
    setEfValue(String(collection.config.hnsw?.efSearch ?? 48));
    setConditions([]);
    setResponse(null);
    setError(null);
  }, [collection.name, collection.config.dimension, collection.config.hnsw?.efSearch]);

  const executeSearch = async () => {
    setError(null);
    setSearching(true);
    try {
      const k = Number.parseInt(kValue, 10);
      const ef =
        collection.config.index === 'hnsw' ? Number.parseInt(efValue, 10) || undefined : undefined;

      const activeConditions = conditions.filter((c) => c.field.trim().length > 0);
      const filter: MetadataFilter | undefined =
        activeConditions.length > 0 ? { combinator, conditions: activeConditions } : undefined;

      if (queryMode === 'text') {
        const res = await collkalApi.search(collection.name, {
          text: textQuery,
          k,
          withPayload,
          withVector,
          ef,
          filter,
          mode: searchMode,
        });
        setResponse(res);
      } else {
        const vec = vectorText
          .replace(/^\[|\]$/g, '')
          .split(/[,\s]+/)
          .filter((s) => s.length > 0)
          .map((s) => Number(s));

        if (vec.some((n) => Number.isNaN(n))) {
          throw new Error('Query vector must contain valid comma-separated numbers');
        }

        const res = await collkalApi.search(collection.name, {
          vector: vec,
          k,
          withPayload,
          withVector,
          ef,
          filter,
        });
        setResponse(res);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      setResponse(null);
    } finally {
      setSearching(false);
    }
  };

  useEffect(() => {
    if (points.length > 0) {
      void executeSearch();
    } else {
      setResponse(null);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [collection.name, version]);

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    void executeSearch();
  };

  const addFilterCondition = () => {
    setConditions((prev) => [...prev, { field: 'category', op: 'eq', value: 'storage' }]);
  };

  const updateCondition = (idx: number, patch: Partial<FilterCondition>) => {
    setConditions((prev) => prev.map((c, i) => (i === idx ? { ...c, ...patch } : c)));
  };

  const removeCondition = (idx: number) => {
    setConditions((prev) => prev.filter((_, i) => i !== idx));
  };

  const hits = response?.hits ?? [];
  const hitIdSet = useMemo(() => new Set(hits.map((h) => h.id)), [hits]);

  return (
    <div className="space-y-6">
      {/* Search Form */}
      <form
        onSubmit={handleSubmit}
        className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-5 space-y-4"
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              {collection.config.index === 'hnsw'
                ? 'HNSW Approximate Nearest-Neighbor Search'
                : 'Exact Flat Nearest-Neighbor Search'}
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Query by natural language (auto-embedded in Node.js) or raw Float32 coordinates with optional payload filters.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {queryMode === 'text' && (
              <div className="flex items-center gap-0.5 p-1 bg-slate-100 dark:bg-slate-800 rounded-md">
                {(['vector', 'bm25', 'hybrid'] as SearchMode[]).map((m) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => setSearchMode(m)}
                    className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                      searchMode === m
                        ? 'bg-white dark:bg-slate-900 text-blue-700 dark:text-blue-400 shadow-xs'
                        : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
                    }`}
                  >
                    {m === 'vector' ? 'Vector' : m === 'bm25' ? 'BM25' : 'Hybrid RRF'}
                  </button>
                ))}
              </div>
            )}
            <div className="flex items-center gap-1 p-1 bg-slate-100 dark:bg-slate-800 rounded-md">
              <button
                type="button"
                onClick={() => setQueryMode('text')}
                className={`px-3 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  queryMode === 'text'
                    ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 shadow-xs'
                    : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
                }`}
              >
                Semantic Text
              </button>
              <button
                type="button"
                onClick={() => setQueryMode('vector')}
                className={`px-3 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  queryMode === 'vector'
                    ? 'bg-white dark:bg-slate-900 text-slate-900 dark:text-slate-100 shadow-xs'
                    : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
                }`}
              >
                Raw Vector
              </button>
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-end">
          <div className={collection.config.index === 'hnsw' ? 'lg:col-span-6' : 'lg:col-span-7'}>
            {queryMode === 'text' ? (
              <>
                <label htmlFor="query-text" className="block text-xs font-medium text-slate-700 mb-1.5">
                  Natural-Language Query (embedded to {collection.config.dimension}D on Node.js)
                </label>
                <input
                  id="query-text"
                  type="text"
                  value={textQuery}
                  onChange={(e) => setTextQuery(e.target.value)}
                  placeholder="e.g. how does segment compaction reclaim tombstones?"
                  className="w-full px-3 py-2 text-sm bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600 focus:border-blue-600"
                />
              </>
            ) : (
              <>
                <label htmlFor="query-vector" className="block text-xs font-medium text-slate-700 mb-1.5">
                  Query Vector ({collection.config.dimension} floats)
                </label>
                <input
                  id="query-vector"
                  type="text"
                  value={vectorText}
                  onChange={(e) => setVectorText(e.target.value)}
                  className="w-full px-3 py-2 text-sm font-mono bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600 focus:border-blue-600"
                />
              </>
            )}
          </div>

          <div className="lg:col-span-2">
            <label htmlFor="query-k" className="block text-xs font-medium text-slate-700 mb-1.5">
              Top-K
            </label>
            <input
              id="query-k"
              type="number"
              min={1}
              max={100}
              value={kValue}
              onChange={(e) => setKValue(e.target.value)}
              className="w-full px-3 py-2 text-sm font-mono tabular-nums bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600 focus:border-blue-600"
            />
          </div>

          {collection.config.index === 'hnsw' && (
            <div className="lg:col-span-2">
              <label htmlFor="query-ef" className="block text-xs font-medium text-slate-700 mb-1.5">
                efSearch
              </label>
              <input
                id="query-ef"
                type="number"
                min={8}
                max={512}
                value={efValue}
                onChange={(e) => setEfValue(e.target.value)}
                className="w-full px-3 py-2 text-sm font-mono tabular-nums bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-2 focus:ring-blue-600 focus:border-blue-600"
              />
            </div>
          )}

          <div className={collection.config.index === 'hnsw' ? 'lg:col-span-2' : 'lg:col-span-3'}>
            <button
              type="submit"
              disabled={searching}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2 text-sm font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
            >
              <Search className="w-4 h-4" />
              {searching ? 'Searching...' : 'Search'}
            </button>
          </div>
        </div>

        {/* Metadata Filter Builder */}
        <div className="pt-3 border-t border-slate-100 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-xs text-slate-700 font-medium">
              <Filter className="w-3.5 h-3.5 text-slate-400" />
              <span>Metadata Payload Filter</span>
              {conditions.length > 1 && (
                <select
                  value={combinator}
                  onChange={(e) => setCombinator(e.target.value as 'and' | 'or')}
                  className="ml-2 px-2 py-0.5 text-xs font-mono bg-slate-100 border border-slate-200 rounded"
                >
                  <option value="and">Match ALL (AND)</option>
                  <option value="or">Match ANY (OR)</option>
                </select>
              )}
            </div>
            <button
              type="button"
              onClick={addFilterCondition}
              className="inline-flex items-center gap-1 text-xs font-medium text-blue-600 hover:text-blue-800 transition-colors"
            >
              <Plus className="w-3.5 h-3.5" />
              Add Filter Rule
            </button>
          </div>

          {conditions.length > 0 && (
            <div className="space-y-2">
              {conditions.map((cond, idx) => (
                <div key={idx} className="flex flex-wrap items-center gap-2">
                  <input
                    type="text"
                    value={cond.field}
                    onChange={(e) => updateCondition(idx, { field: e.target.value })}
                    placeholder="field (e.g. category, year, tags)"
                    className="w-40 px-2.5 py-1.5 text-xs font-mono bg-white border border-slate-300 rounded"
                  />
                  <select
                    value={cond.op}
                    onChange={(e) =>
                      updateCondition(idx, { op: e.target.value as FilterOperator })
                    }
                    className="px-2.5 py-1.5 text-xs font-mono bg-white border border-slate-300 rounded"
                  >
                    <option value="eq">== (eq)</option>
                    <option value="neq">!= (neq)</option>
                    <option value="gt">&gt; (gt)</option>
                    <option value="gte">&gt;= (gte)</option>
                    <option value="lt">&lt; (lt)</option>
                    <option value="lte">&lt;= (lte)</option>
                    <option value="contains">contains</option>
                    <option value="in">in (comma list)</option>
                  </select>
                  <input
                    type="text"
                    value={Array.isArray(cond.value) ? cond.value.join(', ') : String(cond.value)}
                    onChange={(e) => updateCondition(idx, { value: e.target.value })}
                    placeholder="value"
                    className="flex-1 min-w-[140px] px-2.5 py-1.5 text-xs font-mono bg-white border border-slate-300 rounded"
                  />
                  <button
                    type="button"
                    onClick={() => removeCondition(idx)}
                    className="p-1.5 text-slate-400 hover:text-red-600 transition-colors"
                    aria-label="Remove filter rule"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-6 text-xs text-slate-600">
          <label className="inline-flex items-center gap-2 cursor-pointer">
            <input
              type="checkbox"
              checked={withPayload}
              onChange={(e) => setWithPayload(e.target.checked)}
              className="h-3.5 w-3.5 rounded border-slate-300 text-blue-600 focus:ring-blue-600"
            />
            <span>Include payload</span>
          </label>
          <label className="inline-flex items-center gap-2 cursor-pointer">
            <input
              type="checkbox"
              checked={withVector}
              onChange={(e) => setWithVector(e.target.checked)}
              className="h-3.5 w-3.5 rounded border-slate-300 text-blue-600 focus:ring-blue-600"
            />
            <span>Include stored vector</span>
          </label>
          {collection.config.normalizeVectors && (
            <span className="text-slate-500">Auto L2-normalized before scan</span>
          )}
        </div>

        {error && (
          <div className="px-3 py-2.5 text-xs text-red-800 bg-red-50 border border-red-200 rounded-md">
            {error}
          </div>
        )}
      </form>

      {/* Results + Scatter Plot */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        <div className="xl:col-span-7 min-w-0 bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-5 py-3.5 bg-slate-50 dark:bg-slate-800/70 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-4">
            <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">Ranked Neighbors</h3>
            {response && (
              <span className="text-xs font-mono tabular-nums text-slate-600 dark:text-slate-300 px-2 py-0.5 rounded bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 whitespace-nowrap">
                {hits.length} hit{hits.length === 1 ? '' : 's'} · {response.indexUsed} ·{' '}
                {response.elapsedMs.toFixed(3)} ms
                {response.filteredCount > 0 ? ` · ${response.filteredCount} filtered out` : ''}
              </span>
            )}
          </div>

          {points.length === 0 ? (
            <div className="px-5 py-10 text-center text-sm text-slate-500">
              This collection has no live points yet. Switch to Points to upsert vectors or documents.
            </div>
          ) : hits.length === 0 ? (
            <div className="px-5 py-10 text-center text-sm text-slate-500">
              No matching neighbors returned. Try broadening your metadata filter or running a query.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50 text-xs font-medium text-slate-500">
                    <th className="py-2.5 px-4 w-10">#</th>
                    <th className="py-2.5 px-4">Point</th>
                    <th className="py-2.5 px-4 text-right">Distance</th>
                    <th className="py-2.5 px-4">Source</th>
                  </tr>
                </thead>
                <tbody className="text-sm">
                  {hits.map((hit, idx) => {
                    const plain = hit.payload ? payloadToPlain(hit.payload) : null;
                    const title = typeof plain?.title === 'string' ? plain.title : null;
                    const body = typeof plain?.body === 'string' ? plain.body : null;
                    const restMeta = plain
                      ? Object.entries(plain).filter(([k]) => k !== 'title' && k !== 'body')
                      : [];

                    return (
                      <tr key={hit.id} className="hover:bg-slate-50/70 transition-colors align-top">
                        <td className="py-3 px-4 font-mono text-xs text-slate-400 tabular-nums">
                          {idx + 1}
                        </td>
                        <td className="py-3 px-4">
                          <div className="flex flex-wrap items-baseline gap-2">
                            <span className="font-mono text-xs font-semibold text-slate-900">
                              {hit.id}
                            </span>
                            {title && <span className="text-xs font-medium text-slate-800">{title}</span>}
                          </div>
                          {body && (
                            <p className="text-xs text-slate-600 mt-1 leading-relaxed">{body}</p>
                          )}
                          {withPayload && restMeta.length > 0 && (
                            <div className="mt-1 font-mono text-[11px] text-slate-500">
                              {restMeta
                                .map(([k, v]) => `${k}=${Array.isArray(v) ? v.join(',') : String(v)}`)
                                .join(' · ')}
                            </div>
                          )}
                          {withVector && hit.vector && (
                            <div className="font-mono text-[11px] text-slate-400 tabular-nums mt-1 truncate max-w-[340px]">
                              [{hit.vector.slice(0, 8).map((v) => v.toFixed(3)).join(', ')}
                              {hit.vector.length > 8 ? ', ...' : ''}]
                            </div>
                          )}
                        </td>
                        <td className="py-3 px-4 text-right font-mono text-xs text-slate-900 tabular-nums whitespace-nowrap">
                          {hit.distance.toFixed(6)}
                        </td>
                        <td className="py-3 px-4 font-mono text-xs text-slate-600 whitespace-nowrap">
                          {hit.source ?? 'mutable'}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="xl:col-span-5 min-w-0 space-y-3">
          <div className="relative grid grid-cols-2 p-1 bg-slate-100 dark:bg-slate-800 rounded-md w-fit ml-auto">
            <span
              aria-hidden="true"
              className={`absolute top-1 bottom-1 left-1 w-[calc(50%-4px)] rounded bg-[#0b40ff] shadow-xs transition-transform duration-250 ease-out pointer-events-none ${
                vizTab === 'graph' ? 'translate-x-full' : 'translate-x-0'
              }`}
            />
            <button
              type="button"
              onClick={() => setVizTab('scatter')}
              className={`relative z-10 px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                vizTab === 'scatter'
                  ? 'text-white'
                  : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
              }`}
            >
              2D PCA Plot
            </button>
            <button
              type="button"
              onClick={() => setVizTab('graph')}
              className={`relative z-10 px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                vizTab === 'graph'
                  ? 'text-white'
                  : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-200'
              }`}
            >
              HNSW Graph
            </button>
          </div>

          {vizTab === 'scatter' ? (
            <VectorScatterPlot
              points={points}
              queryVector={response?.queryVector ?? null}
              results={hits}
              dimension={collection.config.dimension}
            />
          ) : (
            <HnswGraphPanel
              collectionName={collection.name}
              isHnsw={collection.config.index === 'hnsw'}
              version={version}
              highlightIds={hitIdSet}
            />
          )}
        </div>
      </div>
    </div>
  );
}
