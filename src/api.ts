import {
  BenchmarkConfig,
  BenchmarkHistoryResponse,
  CollectionConfig,
  CollectionExportSnapshot,
  CollectionSnapshot,
  CompactionReport,
  DatabaseStateResponse,
  DurabilityLevel,
  HnswGraphSnapshot,
  LivePointInspection,
  MetadataFilter,
  PersistedBenchmarkRun,
  SchemaInferenceReport,
  SearchMode,
  SearchResponse,
  ServerComputeCapabilities,
  WalDoctorReport,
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

  getComputeCapabilities: () => request<ServerComputeCapabilities>('/api/compute'),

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

  getHnswGraph: (name: string, maxNodes = 120) =>
    request<HnswGraphSnapshot>(
      `/api/collections/${encodeURIComponent(name)}/hnsw-graph?maxNodes=${encodeURIComponent(String(maxNodes))}`
    ),

  exportCollection: (name: string) =>
    request<CollectionExportSnapshot>(
      `/api/collections/${encodeURIComponent(name)}/export`
    ),

  importCollectionSnapshot: (snapshot: CollectionExportSnapshot, overrideName?: string) =>
    request<{ collection: CollectionSnapshot; restoredPoints: number; state: DatabaseStateResponse }>(
      '/api/collections/import',
      {
        method: 'POST',
        body: JSON.stringify({ ...snapshot, overrideName }),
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
      mode?: SearchMode;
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
    request<PersistedBenchmarkRun>('/api/benchmark', {
      method: 'POST',
      body: JSON.stringify(config),
    }),

  getBenchmarkHistory: () =>
    request<BenchmarkHistoryResponse>('/api/benchmark/history'),

  clearBenchmarkHistory: () =>
    request<{ cleared: boolean; history: PersistedBenchmarkRun[] }>('/api/benchmark/history', {
      method: 'DELETE',
    }),

  getCollectionSchema: (name: string) =>
    request<SchemaInferenceReport>(`/api/collections/${encodeURIComponent(name)}/schema`),

  getWalDoctor: (name: string) =>
    request<WalDoctorReport>(`/api/collections/${encodeURIComponent(name)}/wal-doctor`),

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

  runLabTuner: (name: string, body: Record<string, unknown>) =>
    request<LabTunerResponse>(`/api/collections/${encodeURIComponent(name)}/lab/tuner`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  runLabCodecs: (name: string) =>
    request<LabCodecsResponse>(`/api/collections/${encodeURIComponent(name)}/lab/codecs`, {
      method: 'POST',
      body: '{}',
    }),

  runLabAnomalies: (name: string, body: { method: string; k: number; threshold: number }) =>
    request<LabAnomaliesResponse>(`/api/collections/${encodeURIComponent(name)}/lab/anomalies`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  runLabPlan: (name: string, body: Record<string, unknown>) =>
    request<LabPlanResponse>(`/api/collections/${encodeURIComponent(name)}/lab/plan`, {
      method: 'POST',
      body: JSON.stringify(body),
    }),

  getLabVersions: (name: string) =>
    request<LabVersionHistory>(`/api/collections/${encodeURIComponent(name)}/lab/versions`),

  commitLabVersion: (name: string, message: string, tag?: string) =>
    request<{ committed: string; history: LabVersionHistory }>(
      `/api/collections/${encodeURIComponent(name)}/lab/versions/commit`,
      { method: 'POST', body: JSON.stringify({ message, tag }) }
    ),

  diffLabVersions: (name: string, fromRef: string, toRef: string) =>
    request<LabVersionDiff>(
      `/api/collections/${encodeURIComponent(name)}/lab/versions/diff?from=${encodeURIComponent(fromRef)}&to=${encodeURIComponent(toRef)}`
    ),

  rollbackLabVersion: (name: string, targetRef: string) =>
    request<{
      rolledBackTo: string;
      newHead: string;
      deletedCount: number;
      restoredCount: number;
      points: LivePointInspection[];
      history: LabVersionHistory;
      state: DatabaseStateResponse;
    }>(`/api/collections/${encodeURIComponent(name)}/lab/versions/rollback`, {
      method: 'POST',
      body: JSON.stringify({ targetRef }),
    }),
};

export interface LabTunerPoint {
  label: string;
  recallAtK: number;
  meanLatencyMs: number;
  p95LatencyMs: number;
  qps: number;
  isParetoOptimal: boolean;
}

export interface LabTunerResponse {
  collection: string;
  metric: string;
  vectorCount: number;
  dimension: number;
  topK: number;
  targetRecall: number;
  points: LabTunerPoint[];
  recommended: { label: string; recallAtK: number; meanLatencyMs: number; qps: number } | null;
}

export interface LabCodecsResponse {
  collection: string;
  source: string;
  vectorCount: number;
  dimension: number;
  codecs: Array<{ codec: string; bytes: number; ratio: number; mse: number; savingsPct: number }>;
}

export interface LabAnomaliesResponse {
  collection: string;
  method: string;
  threshold: number;
  totalPoints: number;
  anomalyCount: number;
  results: Array<{ id: string; score: number; isAnomaly: boolean; detail: string; title: string }>;
}

export interface LabPlanResponse {
  collection: string;
  numVectors: number;
  plan: {
    indexStrategy: string;
    filterStrategy: string;
    efSearch: number;
    nprobe: number;
    estimatedDistanceOps: number;
    estimatedLatencyMs: number;
    suggestCompaction: boolean;
    reasons: string[];
    explainText: string;
  };
  cache: {
    lru: { hits: number; misses: number; size: number; capacity: number; hitRate: number };
    semantic: { hits: number; misses: number; size: number; capacity: number; hitRate: number };
    lastProbe: { cacheType: string; status: string; latencyMs: number; similarity: number; hitCount: number } | null;
  };
}

export interface LabVersionHistory {
  collection: string;
  head: string | null;
  tags: Record<string, string>;
  commits: Array<{
    versionId: string;
    parentId: string | null;
    message: string;
    timestamp: number;
    pointCount: number;
    tags: string[];
  }>;
}

export interface LabVersionDiff {
  fromVersion: string;
  toVersion: string;
  added: string[];
  updated: string[];
  deleted: string[];
  totalChanges: number;
}
