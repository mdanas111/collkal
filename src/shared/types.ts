export type PointID = string;

export type DistanceMetric = 'l2' | 'l2Squared' | 'innerProduct' | 'cosine';

export type IndexConfig = 'flat' | 'hnsw';

export type DurabilityLevel = 'relaxed' | 'balanced' | 'strict';

export type ComputeBackendPreference = 'auto' | 'cpu' | 'webgpu' | 'cuda' | 'mps' | 'mlx';

export interface HNSWParams {
  m: number;
  efConstruction: number;
  efSearch: number;
}

export const DEFAULT_HNSW_PARAMS: HNSWParams = {
  m: 16,
  efConstruction: 100,
  efSearch: 64, 
};

export type PayloadValue =
  | { type: 'null' }
  | { type: 'bool'; value: boolean }
  | { type: 'int'; value: number }
  | { type: 'double'; value: number }
  | { type: 'string'; value: string }
  | { type: 'strings'; value: string[] };

export type PayloadMap = Record<string, PayloadValue>;

export type FilterOperator = 'eq' | 'neq' | 'gt' | 'gte' | 'lt' | 'lte' | 'contains' | 'in';

export interface FilterCondition {
  field: string;
  op: FilterOperator;
  value: string | number | boolean | string[];
}

export interface MetadataFilter {
  combinator: 'and' | 'or';
  conditions: FilterCondition[];
}

export interface Point {
  id: PointID;
  vector: number[];
  payload: PayloadMap;
}

export interface ScoredPoint {
  id: PointID;
  distance: number;
  payload?: PayloadMap;
  vector?: number[];
  source?: string;
}

export type SearchMode = 'vector' | 'bm25' | 'hybrid';

export interface SearchRequest {
  vector: number[];
  k: number;
  withPayload?: boolean;
  withVector?: boolean;
  ef?: number;
  filter?: MetadataFilter;
  mode?: SearchMode;
  textQuery?: string; 
}

export interface SearchResponse {
  hits: ScoredPoint[];
  elapsedMs: number;
  indexUsed: IndexConfig;
  searchMode?: SearchMode;
  evaluatedCount: number;
  filteredCount: number;
}

export interface HnswGraphNode {
  id: PointID;
  level: number;
  x: number;
  y: number;
  isEntryPoint: boolean;
  label: string;
}

export interface HnswGraphEdge {
  from: PointID;
  to: PointID;
  layer: number;
}

export interface HnswGraphSnapshot {
  collection: string;
  indexType: IndexConfig;
  maxLevel: number;
  entryPointId: PointID | null;
  m: number;
  efConstruction: number;
  efSearch: number;
  nodes: HnswGraphNode[];
  edges: HnswGraphEdge[];
}

export interface CollectionExportSnapshot {
  format: 'collkal-snapshot-v1';
  exportedAt: string;
  config: CollectionConfig;
  points: Array<{
    id: PointID;
    vector: number[];
    payload: Record<string, unknown>;
  }>;
}

export interface CollectionConfig {
  name: string;
  dimension: number;
  metric: DistanceMetric;
  index: IndexConfig;
  normalizeVectors: boolean;
  hnsw?: HNSWParams;
}

export interface DatabaseConfig {
  durability: DurabilityLevel;
  compute: ComputeBackendPreference;
  mutableSegmentMaxPoints: number;
  mutableSegmentMaxBytes: number;
  tombstoneRatioCompact: number;
}

export const DEFAULT_DATABASE_CONFIG: DatabaseConfig = {
  durability: 'balanced',
  compute: 'cpu',
  mutableSegmentMaxPoints: 10_000,
  mutableSegmentMaxBytes: 64 * 1024 * 1024,
  tombstoneRatioCompact: 0.2,
};

export const STORAGE_FORMAT_VERSION = 1;

export const COLLKAL_LIMITS = {
  maxPointIDUTF8ByteCount: 512,
  maxCollectionNameUTF8ByteCount: 128,
} as const;

export interface DatabaseMetaDocument {
  formatVersion: number;
  config: DatabaseConfig;
}

export interface CatalogDocument {
  formatVersion: number;
  collections: Record<string, string>;
}

export interface CollectionMetaDocument {
  formatVersion: number;
  config: CollectionConfig;
  nextSegmentId: number;
  nextRowId: number;
}

export interface ManifestDocument {
  formatVersion: number;
  generation: number;
  segmentIds: number[];
  walEpoch: number;
}

export interface SegmentMetaDocument {
  formatVersion: number;
  segmentId: number;
  dimension: number;
  rowCount: number;
  index: IndexConfig;
  vectorsCrc32: number;
  idsCrc32: number;
  payloadsCrc32: number;
  tombstonesCrc32: number;
  vectorBytes: number;
}

export interface WALSealSegmentV2Payload {
  segmentId: number;
  rowCount: number;
  vectorsCrc32: number;
  idsCrc32: number;
  payloadsCrc32: number;
}

export type WALRecord =
  | { kind: 'upsert'; id: PointID; vector: number[]; payload: PayloadMap; crc32: number; synced: boolean; timestamp: number } 
  | { kind: 'delete'; ids: PointID[]; crc32: number; synced: boolean; timestamp: number }
  | { kind: 'checkpointMark'; crc32: number; synced: boolean; timestamp: number }
  | { kind: 'sealSegmentV2'; payload: WALSealSegmentV2Payload; crc32: number; synced: boolean; timestamp: number }
  | { kind: 'corruptedTail'; rawBytes: string; timestamp: number };

export interface RecoveryReport {
  truncatedTornTail: boolean;
  replayedRecords: number;
  loadedSegments: number;
  verifiedChecksums: number;
}

export interface CompactionReport {
  compacted: boolean;
  previousSegmentIds: number[];
  newSegmentId: number | null;
  rowsBefore: number;
  rowsAfter: number;
  tombstonesRemoved: number;
  bytesBefore: number;
  bytesAfter: number;
  elapsedMs: number;
}

export interface BenchmarkConfig {
  vectorCount: number;
  dimension: number;
  queries: number;
  k: number;
  metric: DistanceMetric;
  m: number;
  efConstruction: number;
  efSearch: number;
}

export interface BenchmarkResult {
  config: BenchmarkConfig;
  hnswBuildMs: number;
  flatAvgMs: number;
  flatP50Ms: number;
  flatP95Ms: number;
  flatP99Ms: number;
  flatQps: number;
  hnswAvgMs: number;
  hnswP50Ms: number;
  hnswP95Ms: number;
  hnswP99Ms: number;
  hnswQps: number;
  speedup: number;
  recallAtK: number;
  memoryEstimateKB: number;
  nodeVersion: string;
  runNumber?: number;
  timestamp?: string;
  recordedAt?: string;
}

export interface PersistedBenchmarkRun extends BenchmarkResult {
  runNumber: number;
  timestamp: string;
  recordedAt?: string;
}

export interface BenchmarkHistoryResponse {
  nextRunNumber: number;
  history: PersistedBenchmarkRun[];
}

export interface InferredFieldInfo {
  name: string;
  type: string;
  required: boolean;
  presentCount: number;
  coveragePct: number;
  observedTypes: string[];
  hasNulls: boolean;
  sampleValues: string[];
}

export interface SchemaInferenceReport {
  collection: string;
  totalPoints: number;
  requiredRatio: number;
  fieldCount: number;
  fields: InferredFieldInfo[];
}

export interface WalDoctorIssue {
  severity: 'error' | 'warning';
  scope: string;
  message: string;
}

export interface WalDoctorSegment {
  segmentId: number;
  rowCount: number;
  vectorBytes: number;
  crcValid: boolean;
  tombstones: number;
  referencedInManifest: boolean;
}

export interface WalDoctorReport {
  collection: string;
  healthy: boolean;
  status: 'healthy' | 'warning' | 'error';
  manifestGeneration: number;
  walRecords: number;
  walCorruptLines: number;
  totalBytes: number;
  segments: WalDoctorSegment[];
  issues: WalDoctorIssue[];
  checkedAt: string;
}

export interface LivePointInspection {
  id: PointID;
  vector: number[];
  payload: PayloadMap;
  source: string;
}

export interface CollectionSnapshot {
  name: string;
  config: CollectionConfig;
  durability: DurabilityLevel;
  liveCount: number;
  tombstoneCount: number;
  mutableCount: number;
  sealedSegments: Array<{
    id: number;
    rowCount: number;
    liveRowCount: number;
    tombstones: PointID[];
    meta: SegmentMetaDocument;
  }>;
  manifest: ManifestDocument;
  walRecords: WALRecord[];
  unsyncedWalCount: number;
  nextSegmentId: number;
  hasUnsealedData: boolean;
  recoveryReport: RecoveryReport;
  hnswStats?: {
    nodeCount: number;
    maxLevel: number;
    m: number;
    efConstruction: number;
    efSearch: number;
  };
}

export interface DiskFileEntry {
  path: string;
  bytes: number;
  isBinary: boolean;
  content: string;
}

export interface ServerRuntimeInfo {
  nodeVersion: string;
  platform: string;
  arch: string;
  pid: number;
  storageRoot: string;
  uptimeSeconds: number;
  rssMB: number;
}

export interface ServerComputeCapabilities {
  cpuModel: string;
  cpuCores: number;
  cudaCompilerAvailable: boolean;
  pythonBackend: string;
  pythonDeviceName: string;
  pythonGpuAvailable: boolean;
  pythonReason: string;
}

export interface DatabaseStateResponse {
  config: DatabaseConfig;
  storagePath: string;
  runtime: ServerRuntimeInfo;
  collections: CollectionSnapshot[];
  diskFiles: DiskFileEntry[];
}

export type CollkalErrorCode =
  | 'invalidDimension'
  | 'invalidPointID'
  | 'invalidArgument'
  | 'zeroVectorNotAllowed'
  | 'collectionExists'
  | 'collectionNotFound'
  | 'backendUnavailable'
  | 'corrupted'
  | 'closed';

export class CollkalError extends Error {
  readonly code: CollkalErrorCode;

  constructor(code: CollkalErrorCode, message: string) {
    super(message);
    this.name = 'CollkalError';
    this.code = code;
  }
}

export function payloadToPlain(payload: PayloadMap): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(payload)) {
    if (v.type === 'null') out[k] = null;
    else out[k] = v.value;
  }
  return out;
}

export function plainToPayload(obj: Record<string, unknown>): PayloadMap {
  const out: PayloadMap = {};
  for (const [k, v] of Object.entries(obj)) {
    if (v === null || v === undefined) {
      out[k] = { type: 'null' };
    } else if (typeof v === 'boolean') {
      out[k] = { type: 'bool', value: v };
    } else if (typeof v === 'number') {
      if (Number.isInteger(v)) out[k] = { type: 'int', value: v };
      else out[k] = { type: 'double', value: v };
    } else if (typeof v === 'string') {
      out[k] = { type: 'string', value: v };
    } else if (Array.isArray(v) && v.every((item) => typeof item === 'string')) {
      out[k] = { type: 'strings', value: v as string[] };
    } else {
      out[k] = { type: 'string', value: JSON.stringify(v) };
    }
  }
  return out;
}
