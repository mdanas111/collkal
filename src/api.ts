import {
  BenchmarkConfig,
  BenchmarkResult,
  CollectionConfig,
  CollectionSnapshot,
  CompactionReport,
  DatabaseStateResponse,
  DurabilityLevel,
  LivePointInspection,
  MetadataFilter,
  SearchResponse,
} from './shared/types';

async function request<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  });
  const data = (await res.json()) as T & { error?: string };
  if (!res.ok) {
    throw new Error(data?.error ?? `Request failed (${res.status})`);
  }
  return data;
}

export const collkalApi = {
  getState: () => request<DatabaseStateResponse>('/api/state'),

  createCollection: (config: CollectionConfig) =>
    request<{ collection: CollectionSnapshot; state: DatabaseStateResponse }>('/api/collections', {
      method: 'POST',
      body: JSON.stringify(config),
    }),

  dropCollection: (name: string) =>
    request<{ dropped: string; state: DatabaseStateResponse }>(
      `/api/collections/${encodeURIComponent(name)}`,
      { method: 'DELETE' }
    ),

  getPoints: (name: string) =>
    request<{ collection: string; points: LivePointInspection[]; snapshot: CollectionSnapshot }>(
      `/api/collections/${encodeURIComponent(name)}/points`
    ),

  upsertPoints: (
    name: string,
    points: Array<{
      id: string;
      vector?: number[];
      text?: string;
      payload?: Record<string, unknown>;
    }>
  ) =>
    request<{ upserted: number; points: LivePointInspection[]; state: DatabaseStateResponse }>(
      `/api/collections/${encodeURIComponent(name)}/upsert`,
      {
        method: 'POST',
        body: JSON.stringify({ points }),
      }
    ),

  deletePoints: (name: string, ids: string[]) =>
    request<{ deleted: number; points: LivePointInspection[]; state: DatabaseStateResponse }>(
      `/api/collections/${encodeURIComponent(name)}/delete`,
      {
        method: 'POST',
        body: JSON.stringify({ ids }),
      }
    ),

  search: (
    name: string,
    body: {
      vector?: number[];
      text?: string;
      k: number;
      withPayload?: boolean;
      withVector?: boolean;
      ef?: number;
      filter?: MetadataFilter;
    }
  ) =>
    request<SearchResponse & { queryVector: number[] }>(
      `/api/collections/${encodeURIComponent(name)}/search`,
      {
        method: 'POST',
        body: JSON.stringify(body),
      }
    ),

  seal: (name: string) =>
    request<{ sealed: boolean; points: LivePointInspection[]; state: DatabaseStateResponse }>(
      `/api/collections/${encodeURIComponent(name)}/seal`,
      { method: 'POST' }
    ),

  compact: (name: string) =>
    request<{
      report: CompactionReport;
      points: LivePointInspection[];
      state: DatabaseStateResponse;
    }>(`/api/collections/${encodeURIComponent(name)}/compact`, { method: 'POST' }),

  injectTornWal: (name: string) =>
    request<{ injected: boolean; state: DatabaseStateResponse }>(
      `/api/collections/${encodeURIComponent(name)}/torn-wal`,
      { method: 'POST' }
    ),

  checkpoint: () =>
    request<{ ok: boolean; state: DatabaseStateResponse }>('/api/database/checkpoint', {
      method: 'POST',
    }),

  reopen: () =>
    request<{ reopened: boolean; state: DatabaseStateResponse }>('/api/database/reopen', {
      method: 'POST',
    }),

  setDurability: (durability: DurabilityLevel) =>
    request<{ durability: DurabilityLevel; state: DatabaseStateResponse }>(
      '/api/database/durability',
      {
        method: 'POST',
        body: JSON.stringify({ durability }),
      }
    ),

  runBenchmark: (config: BenchmarkConfig) =>
    request<BenchmarkResult>('/api/benchmark', {
      method: 'POST',
      body: JSON.stringify(config),
    }),

  runQuickStart: () =>
    request<{ lines: string[] }>('/api/quickstart', {
      method: 'POST',
    }),

  runPythonQuickStart: () =>
    request<{ lines: string[] }>('/api/quickstart/python', {
      method: 'POST',
    }),

  runCppQuickStart: () =>
    request<{ lines: string[] }>('/api/quickstart/cpp', {
      method: 'POST',
    }),
};
