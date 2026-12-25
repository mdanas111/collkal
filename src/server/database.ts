import { performance } from 'node:perf_hooks';
import { crc32String } from '../engine/crc32';
import { VectorDistance, VectorValidation } from '../engine/distance';
import { MultiSegmentMerge } from '../engine/merge';
import {
  BenchmarkConfig,
  BenchmarkResult,
  CatalogDocument,
  CollectionConfig,
  CollectionMetaDocument,
  CollectionSnapshot,
  CompactionReport,
  DatabaseConfig,
  DatabaseMetaDocument,
  DEFAULT_DATABASE_CONFIG,
  DEFAULT_HNSW_PARAMS,
  DiskFileEntry,
  DurabilityLevel,
  LivePointInspection,
  ManifestDocument,
  PayloadMap,
  plainToPayload,
  Point,
  PointID,
  RecoveryReport,
  ScoredPoint,
  SearchRequest,
  SearchResponse,
  SegmentMetaDocument,
  ServerRuntimeInfo,
  STORAGE_FORMAT_VERSION,
  CollkalError,
  WALRecord,
} from '../shared/types';
import { assertSafeCollectionName, NodeDiskStore, NodeLayoutPaths } from './disk';
import { DEMO_KNOWLEDGE_CORPUS, embedTextToVector, SEMANTIC_EMBEDDING_DIM } from './embeddings';
import { matchesMetadataFilter } from './filter';
import { HNSWIndex } from './hnsw';

interface MutableEntry {
  vector: number[];
  payload: PayloadMap;
}

type PointLocation =
  | { kind: 'mutable' }
  | { kind: 'sealed'; segmentId: number; row: number };

interface SealedSegment {
  id: number;
  ids: PointID[];
  vectors: Float32Array;
  payloads: PayloadMap[];
  tombstones: PointID[];
  meta: SegmentMetaDocument;
}

export class NodeCollkalCollection {
  readonly name: string;
  readonly config: CollectionConfig;
  readonly durability: DurabilityLevel;

  private readonly disk: NodeDiskStore;
  private readonly mutableSegmentMaxPoints: number;
  private readonly mutableSegmentMaxBytes: number;
 
  private sealed: SealedSegment[] = [];
  private mutable: Map<PointID, MutableEntry> = new Map();
  private idIndex: Map<PointID, PointLocation> = new Map();
  private epochTombstones: Set<PointID> = new Set();
  private tombstoneCount = 0;
  private nextSegmentId: number;
  private hasUnsealedData = false;
  private unsealedPointCount = 0;
  private unsealedByteCount = 0;
  private walRecords: WALRecord[] = [];
  private manifest: ManifestDocument;
  private acceptingMutations = true;
  private recoveryReport: RecoveryReport;
  private hnsw: HNSWIndex | null = null;

  constructor(params: {
    config: CollectionConfig;
    durability: DurabilityLevel;
    disk: NodeDiskStore;
    mutableSegmentMaxPoints: number;
    mutableSegmentMaxBytes: number;
    nextSegmentId?: number;
  }) {
    assertSafeCollectionName(params.config.name);
    if (!Number.isInteger(params.config.dimension) || params.config.dimension < 1 || params.config.dimension > 4096) {
      throw new CollkalError(
        'invalidArgument',
        `Collection dimension must be between 1 and 4096, got ${params.config.dimension}`
      );
    }

    this.name = params.config.name;
    this.config = {
      ...params.config,
      hnsw:
        params.config.index === 'hnsw'
          ? { ...DEFAULT_HNSW_PARAMS, ...(params.config.hnsw ?? {}) }
          : undefined,
    };
    this.durability = params.durability;
    this.disk = params.disk;
    this.mutableSegmentMaxPoints = params.mutableSegmentMaxPoints;
    this.mutableSegmentMaxBytes = params.mutableSegmentMaxBytes;
    this.nextSegmentId = params.nextSegmentId ?? 1;
    this.manifest = {
      formatVersion: STORAGE_FORMAT_VERSION,
      generation: 0,
      segmentIds: [],
      walEpoch: 0,
    };
    this.recoveryReport = {
      truncatedTornTail: false,
      replayedRecords: 0,
      loadedSegments: 0,
      verifiedChecksums: 0,
    };

    if (this.config.index === 'hnsw' && this.config.hnsw) {
      this.hnsw = new HNSWIndex(this.config.dimension, this.config.metric, this.config.hnsw);
    }

    this.loadSealedFromDisk();
    this.replayWALFromDisk();
    this.rebuildHNSWIndexIfNeeded();
  }

  private ensureAcceptingMutations(): void {
    if (!this.acceptingMutations) {
      throw new CollkalError('closed', 'Collection is closed');
    }
  }

  private rebuildHNSWIndexIfNeeded(): void {
    if (!this.hnsw) return;
    this.hnsw.clear();
    for (const id of this.idIndex.keys()) {
      const entry = this.lookupLive(id);
      if (entry) {
        this.hnsw.upsert(id, entry.vector);
      }
    }
  }

  private loadSealedFromDisk(): void {
    const manifestPath = NodeLayoutPaths.manifest(this.name);
    const loadedManifest = this.disk.readJSON<ManifestDocument>(manifestPath);
    if (loadedManifest) {
      if (loadedManifest.formatVersion !== STORAGE_FORMAT_VERSION) {
        throw new CollkalError( 
          'corrupted',
          `Unsupported MANIFEST formatVersion ${loadedManifest.formatVersion}`
        );
      }
      this.manifest = loadedManifest;
    }

    // Recovery cleanup: remove unlisted segment directories & leftover tmp files
    this.disk.removeUnlistedSegmentDirs(
      NodeLayoutPaths.segmentsDir(this.name),
      new Set(this.manifest.segmentIds)
    );
    this.disk.removeLeftoverTmpFiles(NodeLayoutPaths.collectionDir(this.name));

    let verifiedChecksums = 0;
    for (const segmentId of this.manifest.segmentIds) {
      const meta = this.disk.readJSON<SegmentMetaDocument>(
        NodeLayoutPaths.segmentMeta(this.name, segmentId)
      );
      const ids = this.disk.readJSON<PointID[]>(NodeLayoutPaths.idsJson(this.name, segmentId));
      const payloads = this.disk.readJSON<PayloadMap[]>(
        NodeLayoutPaths.payloadJson(this.name, segmentId)
      );
      const tombstones =
        this.disk.readJSON<PointID[]>(NodeLayoutPaths.tombstonesJson(this.name, segmentId)) ?? [];

      if (!meta || !ids || !payloads) {
        throw new CollkalError(
          'corrupted',
          `Missing segment files for segment ${segmentId} listed in MANIFEST.json`
        );
      }
      if (meta.dimension !== this.config.dimension) {
        throw new CollkalError(
          'corrupted',
          `Segment ${segmentId} dimension mismatch: ${meta.dimension} vs ${this.config.dimension}`
        );
      }

      const vectors = this.disk.readVectorsBin(
        NodeLayoutPaths.vectorsBin(this.name, segmentId),
        meta.vectorsCrc32,
        meta.rowCount * this.config.dimension
      );
      const idsCrc = crc32String(JSON.stringify(ids));
      const payloadsCrc = crc32String(JSON.stringify(payloads));
      const tombstonesCrc = crc32String(JSON.stringify(tombstones));

      if (
        idsCrc !== meta.idsCrc32 ||
        payloadsCrc !== meta.payloadsCrc32 ||
        tombstonesCrc !== meta.tombstonesCrc32
      ) {
        throw new CollkalError(
          'corrupted',
          `CRC-32 checksum mismatch on segment ${segmentId} metadata files`
        );
      }
      verifiedChecksums += 4;

      const segment: SealedSegment = {
        id: segmentId,
        ids,
        vectors,
        payloads,
        tombstones,
        meta,
      };
      this.sealed.push(segment);

      for (let row = 0; row < segment.ids.length; row++) {
        this.idIndex.set(segment.ids[row], { kind: 'sealed', segmentId, row });
      }
      for (const tombId of segment.tombstones) {
        this.idIndex.delete(tombId);
        this.tombstoneCount += 1;
      }

      if (segmentId >= this.nextSegmentId) {
        this.nextSegmentId = segmentId + 1;
      }
    }

    this.recoveryReport.loadedSegments = this.sealed.length;
    this.recoveryReport.verifiedChecksums = verifiedChecksums;
  }

  private replayWALFromDisk(): void {
    const walPath = NodeLayoutPaths.walLog(this.name);
    const rawLines = this.disk.readWALLines(walPath);
    if (rawLines.length === 0) {
      this.walRecords = [];
      return;
    }

    const validRecords: WALRecord[] = [];
    let truncatedTornTail = false;

    for (const line of rawLines) {
      try {
        const rec = JSON.parse(line) as WALRecord;
        if (!rec || rec.kind === 'corruptedTail') {
          truncatedTornTail = true;
          break;
        }
        const expectedCrc = this.computeRecordCrc(rec);
        if (rec.crc32 !== expectedCrc) {
          truncatedTornTail = true;
          break;
        }
        validRecords.push({ ...rec, synced: true });
      } catch {
        truncatedTornTail = true;
        break;
      }
    }

    if (truncatedTornTail) {
      this.disk.writeWALFile(
        walPath,
        validRecords.map((r) => JSON.stringify(r)),
        true
      );
    }

    const publishedIds = new Set(this.sealed.map((s) => s.id));
    let startIdx = 0;
    for (let i = validRecords.length - 1; i >= 0; i--) {
      const rec = validRecords[i];
      if (rec.kind === 'sealSegmentV2' && publishedIds.has(rec.payload.segmentId)) {
        startIdx = i + 1;
        break;
      }
    }

    let replayed = 0;
    for (let i = startIdx; i < validRecords.length; i++) {
      const rec = validRecords[i];
      if (rec.kind === 'upsert') {
        VectorValidation.requireDimension(rec.vector, this.config.dimension);
        this.mutable.set(rec.id, { vector: [...rec.vector], payload: { ...rec.payload } });
        this.idIndex.set(rec.id, { kind: 'mutable' });
        this.epochTombstones.delete(rec.id);
        this.hasUnsealedData = true;
        replayed += 1;
      } else if (rec.kind === 'delete') {
        for (const id of rec.ids) {
          this.applyDeleteInMemory(id);
        }
        this.hasUnsealedData = true;
        replayed += 1;
      }
    }

    this.walRecords = validRecords;
    if (this.hasUnsealedData) {
      this.unsealedPointCount = this.mutable.size + this.epochTombstones.size;
      this.unsealedByteCount = Array.from(this.mutable.values()).reduce(
        (sum, e) => sum + e.vector.length * 4,
        0
      );
    }

    this.recoveryReport.truncatedTornTail = truncatedTornTail;
    this.recoveryReport.replayedRecords = replayed;
  }

  private computeRecordCrc(record: Exclude<WALRecord, { kind: 'corruptedTail' }>): number {
    if (record.kind === 'upsert') {
      return crc32String(JSON.stringify({ k: 'upsert', id: record.id, v: record.vector, p: record.payload }));
    }
    if (record.kind === 'delete') {
      return crc32String(JSON.stringify({ k: 'delete', ids: record.ids }));
    }
    if (record.kind === 'checkpointMark') {
      return crc32String(JSON.stringify({ k: 'checkpointMark', t: record.timestamp }));
    }
    return crc32String(JSON.stringify({ k: 'sealSegmentV2', p: record.payload }));
  }

  private persistWAL(sync: boolean): void {
    const lines = this.walRecords.map((r) =>
      r.kind === 'corruptedTail' ? r.rawBytes : JSON.stringify(r)
    );
    this.disk.writeWALFile(NodeLayoutPaths.walLog(this.name), lines, sync);
  }

  private appendWALRecords(
    records: Array<Exclude<WALRecord, { kind: 'corruptedTail' }>>,
    forceSync = false
  ): void {
    const shouldSync = forceSync || this.durability === 'strict';
    for (const rec of records) {
      this.walRecords.push({ ...rec, synced: shouldSync });
    }
    if (!shouldSync && this.durability === 'balanced') {
      const unsynced = this.walRecords.filter((r) => r.kind !== 'corruptedTail' && !r.synced).length;
      if (unsynced >= 64) {
        this.syncWAL();
        return;
      }
    }
    this.persistWAL(shouldSync);
  }

  private syncWAL(): void {
    this.walRecords = this.walRecords.map((r) =>
      r.kind === 'corruptedTail' ? r : { ...r, synced: true }
    );
    this.persistWAL(true);
  }

  private applyDeleteInMemory(id: PointID): void {
    const loc = this.idIndex.get(id);
    if (loc) {
      this.idIndex.delete(id);
      this.tombstoneCount += 1;
      if (loc.kind === 'mutable') {
        this.mutable.delete(id);
      }
    } else {
      this.mutable.delete(id);
    }
    if (this.sealed.some((s) => s.ids.includes(id))) {
      this.epochTombstones.add(id);
    }
    if (this.hnsw) {
      this.hnsw.delete(id);
    }
  }

  upsert(points: Point[]): void {
    if (points.length === 0) return;
    if (points.length > 2000) {
      throw new CollkalError('invalidArgument', 'Batch upsert exceeds 2,000 points limit');
    }
    this.ensureAcceptingMutations();

    const prepared: Array<{ id: PointID; vector: number[]; payload: PayloadMap }> = [];
    for (const point of points) {
      VectorValidation.requirePointID(point.id);
      VectorValidation.requireDimension(point.vector, this.config.dimension);
      const vector = this.config.normalizeVectors
        ? VectorValidation.normalized(point.vector)
        : point.vector.map((x) => Math.fround(x));
      prepared.push({ id: point.id, vector, payload: { ...point.payload } });
    }

    const now = Date.now();
    const records = prepared.map((item) => {
      const draft = {
        kind: 'upsert' as const,
        id: item.id,
        vector: item.vector,
        payload: item.payload,
        crc32: 0,
        synced: false,
        timestamp: now,
      };
      draft.crc32 = this.computeRecordCrc(draft);
      return draft;
    });
    this.appendWALRecords(records);

    let addedBytes = 0;
    for (const item of prepared) {
      this.mutable.set(item.id, { vector: item.vector, payload: item.payload });
      this.idIndex.set(item.id, { kind: 'mutable' });
      this.epochTombstones.delete(item.id);
      if (this.hnsw) {
        this.hnsw.upsert(item.id, item.vector);
      }
      addedBytes += item.vector.length * 4;
    }

    this.hasUnsealedData = true;
    this.unsealedPointCount += prepared.length;
    this.unsealedByteCount += addedBytes;

    if (
      this.unsealedPointCount >= this.mutableSegmentMaxPoints ||
      this.unsealedByteCount >= this.mutableSegmentMaxBytes
    ) {
      this.seal();
    }
  }

  delete(ids: PointID[]): void {
    if (ids.length === 0) return;
    this.ensureAcceptingMutations();

    const draft = {
      kind: 'delete' as const,
      ids: [...ids],
      crc32: 0,
      synced: false,
      timestamp: Date.now(),
    };
    draft.crc32 = this.computeRecordCrc(draft);
    this.appendWALRecords([draft]);

    for (const id of ids) {
      this.applyDeleteInMemory(id);
    }

    this.hasUnsealedData = true;
    this.unsealedPointCount += ids.length;

    if (this.unsealedPointCount >= this.mutableSegmentMaxPoints) {
      this.seal();
    }
  }

  private lookupLive(id: PointID): MutableEntry | null {
    const loc = this.idIndex.get(id);
    if (!loc) return null;
    if (loc.kind === 'mutable') {
      return this.mutable.get(id) ?? null;
    }
    const seg = this.sealed.find((s) => s.id === loc.segmentId);
    if (!seg || loc.row >= seg.ids.length) return null;
    const start = loc.row * this.config.dimension;
    const vector = Array.from(seg.vectors.slice(start, start + this.config.dimension));
    return { vector, payload: seg.payloads[loc.row] };
  }

  private lookupSource(id: PointID): string {
    const loc = this.idIndex.get(id);
    if (!loc || loc.kind === 'mutable') return 'mutable';
    return `seg-${String(loc.segmentId).padStart(6, '0')}`;
  }

  listLivePoints(): LivePointInspection[] {
    const out: LivePointInspection[] = [];
    for (const [id, loc] of this.idIndex.entries()) {
      const entry = this.lookupLive(id);
      if (!entry) continue;
      out.push({
        id,
        vector: entry.vector,
        payload: entry.payload,
        source:
          loc.kind === 'mutable'
            ? 'mutable'
            : `seg-${String(loc.segmentId).padStart(6, '0')}`,
      });
    }
    out.sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
    return out;
  }

  search(request: SearchRequest): SearchResponse {
    const t0 = performance.now();
    VectorValidation.requireDimension(request.vector, this.config.dimension);
    if (!Number.isInteger(request.k) || request.k < 1 || request.k > 500) {
      throw new CollkalError('invalidArgument', `k must be between 1 and 500, got ${request.k}`);
    }
    if (this.idIndex.size === 0) {
      return {
        hits: [],
        elapsedMs: performance.now() - t0,
        indexUsed: this.config.index,
        evaluatedCount: 0,
        filteredCount: 0,
      };
    }

    const query = this.config.normalizeVectors
      ? VectorValidation.normalized(request.vector)
      : request.vector.map((x) => Math.fround(x));

    const withPayload = request.withPayload ?? false;
    const withVector = request.withVector ?? false;
    const filter = request.filter;

    // HNSW path
    if (this.config.index === 'hnsw' && this.hnsw) {
      let filteredOut = 0;
      const predicate =
        filter && filter.conditions.length > 0
          ? (id: PointID) => {
              const entry = this.lookupLive(id);
              const ok = entry ? matchesMetadataFilter(entry.payload, filter) : false;
              if (!ok) filteredOut += 1;
              return ok;
            }
          : undefined;

      const rawHits = this.hnsw.search(query, request.k, request.ef, predicate);
      const hits: ScoredPoint[] = rawHits.map((h) => {
        const entry = this.lookupLive(h.id);
        return {
          id: h.id,
          distance: h.distance,
          payload: withPayload && entry ? { ...entry.payload } : undefined,
          vector: withVector && entry ? [...entry.vector] : undefined,
          source: `${this.lookupSource(h.id)} (hnsw)`,
        };
      });

      return {
        hits,
        elapsedMs: performance.now() - t0,
        indexUsed: 'hnsw',
        evaluatedCount: this.idIndex.size,
        filteredCount: filteredOut,
      };
    }

    // Exact FlatIndex multi-segment merge path
    const dim = this.config.dimension;
    const parts: ScoredPoint[][] = [];
    let evaluatedCount = 0;
    let filteredCount = 0;

    for (const segment of this.sealed) {
      const hits: ScoredPoint[] = [];
      for (let row = 0; row < segment.ids.length; row++) {
        const id = segment.ids[row];
        const loc = this.idIndex.get(id);
        if (!loc || loc.kind !== 'sealed' || loc.segmentId !== segment.id || loc.row !== row) {
          continue;
        }
        evaluatedCount += 1;
        if (!matchesMetadataFilter(segment.payloads[row], filter)) {
          filteredCount += 1;
          continue;
        }
        const offset = row * dim;
        const distance = VectorDistance.distanceSlice(
          query,
          0,
          segment.vectors,
          offset,
          dim,
          this.config.metric
        );
        hits.push({
          id,
          distance,
          payload: withPayload ? { ...segment.payloads[row] } : undefined,
          vector: withVector ? Array.from(segment.vectors.slice(offset, offset + dim)) : undefined,
          source: `seg-${String(segment.id).padStart(6, '0')}`,
        });
      }
      if (hits.length > 0) {
        hits.sort((a, b) => (a.distance !== b.distance ? a.distance - b.distance : a.id < b.id ? -1 : 1));
        parts.push(hits.slice(0, request.k));
      }
    }

    if (this.mutable.size > 0) {
      const hits: ScoredPoint[] = [];
      for (const [id, entry] of this.mutable.entries()) {
        const loc = this.idIndex.get(id);
        if (!loc || loc.kind !== 'mutable') continue;
        evaluatedCount += 1;
        if (!matchesMetadataFilter(entry.payload, filter)) {
          filteredCount += 1;
          continue;
        }
        const distance = VectorDistance.distance(query, entry.vector, this.config.metric);
        hits.push({
          id,
          distance,
          payload: withPayload ? { ...entry.payload } : undefined,
          vector: withVector ? [...entry.vector] : undefined,
          source: 'mutable',
        });
      }
      if (hits.length > 0) {
        hits.sort((a, b) => (a.distance !== b.distance ? a.distance - b.distance : a.id < b.id ? -1 : 1));
        parts.push(hits.slice(0, request.k));
      }
    }

    return {
      hits: MultiSegmentMerge.topK(parts, request.k),
      elapsedMs: performance.now() - t0,
      indexUsed: 'flat',
      evaluatedCount,
      filteredCount,
    };
  }

  count(includeTombstones = false): number {
    return includeTombstones ? this.idIndex.size + this.tombstoneCount : this.idIndex.size;
  }

  checkpoint(): void {
    this.ensureAcceptingMutations();
    if (this.hasUnsealedData && (this.mutable.size > 0 || this.epochTombstones.size > 0)) {
      this.seal();
      return;
    }
    const mark = {
      kind: 'checkpointMark' as const,
      crc32: 0,
      synced: true,
      timestamp: Date.now(),
    };
    mark.crc32 = this.computeRecordCrc(mark);
    this.appendWALRecords([mark], true);
    this.syncWAL();
  }

  seal(): boolean {
    this.ensureAcceptingMutations();
    if (!this.hasUnsealedData || (this.mutable.size === 0 && this.epochTombstones.size === 0)) {
      return false;
    }

    const segmentId = this.nextSegmentId;
    this.nextSegmentId = segmentId + 1;

    this.persistCollectionMeta();

    const rows = Array.from(this.mutable.entries()).sort(([a], [b]) => (a < b ? -1 : 1));
    const ids = rows.map(([id]) => id);
    const flatVectors = new Float32Array(rows.length * this.config.dimension);
    const payloads: PayloadMap[] = [];
    rows.forEach(([, entry], rowIndex) => {
      payloads.push(entry.payload);
      for (let d = 0; d < this.config.dimension; d++) {
        flatVectors[rowIndex * this.config.dimension + d] = Math.fround(entry.vector[d]);
      }
    });
    const tombstones = Array.from(this.epochTombstones).sort();

    const writtenVec = this.disk.writeVectorsBinAtomic(
      NodeLayoutPaths.vectorsBin(this.name, segmentId),
      flatVectors
    );
    this.disk.writeJSONAtomic(NodeLayoutPaths.idsJson(this.name, segmentId), ids, true);
    this.disk.writeJSONAtomic(NodeLayoutPaths.payloadJson(this.name, segmentId), payloads, true);
    this.disk.writeJSONAtomic(NodeLayoutPaths.tombstonesJson(this.name, segmentId), tombstones, true);

    const meta: SegmentMetaDocument = {
      formatVersion: STORAGE_FORMAT_VERSION,
      segmentId,
      dimension: this.config.dimension,
      rowCount: rows.length,
      index: this.config.index,
      vectorsCrc32: writtenVec.crc32,
      idsCrc32: crc32String(JSON.stringify(ids)),
      payloadsCrc32: crc32String(JSON.stringify(payloads)),
      tombstonesCrc32: crc32String(JSON.stringify(tombstones)),
      vectorBytes: writtenVec.bytes,
    };
    this.disk.writeJSONAtomic(NodeLayoutPaths.segmentMeta(this.name, segmentId), meta, true);

    const sealRecord = {
      kind: 'sealSegmentV2' as const,
      payload: {
        segmentId,
        rowCount: rows.length,
        vectorsCrc32: meta.vectorsCrc32,
        idsCrc32: meta.idsCrc32,
        payloadsCrc32: meta.payloadsCrc32,
      },
      crc32: 0,
      synced: true,
      timestamp: Date.now(),
    };
    sealRecord.crc32 = this.computeRecordCrc(sealRecord);
    this.appendWALRecords([sealRecord], true);

    this.manifest = {
      formatVersion: STORAGE_FORMAT_VERSION,
      generation: this.manifest.generation + 1,
      segmentIds: this.manifest.segmentIds.includes(segmentId)
        ? [...this.manifest.segmentIds]
        : [...this.manifest.segmentIds, segmentId],
      walEpoch: this.manifest.walEpoch + 1,
    };
    this.disk.writeJSONAtomic(NodeLayoutPaths.manifest(this.name), this.manifest, true);

    // Reclaim WAL after atomic MANIFEST publish
    this.walRecords = [];
    this.persistWAL(true);

    const newSegment: SealedSegment = {
      id: segmentId,
      ids,
      vectors: flatVectors,
      payloads,
      tombstones,
      meta,
    };
    this.sealed.push(newSegment);

    for (let row = 0; row < ids.length; row++) {
      this.idIndex.set(ids[row], { kind: 'sealed', segmentId, row });
    }
    for (const tombId of tombstones) {
      this.idIndex.delete(tombId);
    }

    this.mutable.clear();
    this.epochTombstones.clear();
    this.hasUnsealedData = false;
    this.unsealedPointCount = 0;
    this.unsealedByteCount = 0;
    return true;
  }

  /**
   * Compacts all sealed segments into a single clean immutable segment, stripping
   * superseded rows and tombstones, atomically publishing MANIFEST.json, and deleting
   * obsolete segment directories from disk.
   */
  compact(): CompactionReport {
    const t0 = performance.now();
    this.ensureAcceptingMutations();

    if (this.hasUnsealedData && (this.mutable.size > 0 || this.epochTombstones.size > 0)) {
      this.seal();
    }

    const previousSegmentIds = this.sealed.map((s) => s.id);
    const rowsBefore = this.sealed.reduce((sum, s) => sum + s.ids.length, 0);
    const tombstonesBefore = this.sealed.reduce((sum, s) => sum + s.tombstones.length, 0);
    const bytesBefore = this.sealed.reduce((sum, s) => sum + s.meta.vectorBytes, 0);

    if (this.sealed.length === 0) {
      return {
        compacted: false,
        previousSegmentIds: [],
        newSegmentId: null,
        rowsBefore: 0,
        rowsAfter: 0,
        tombstonesRemoved: 0,
        bytesBefore: 0,
        bytesAfter: 0,
        elapsedMs: performance.now() - t0,
      };
    }

    // Collect only live rows from sealed segments
    const liveRows: Array<{ id: PointID; vector: number[]; payload: PayloadMap }> = [];
    for (const [id, loc] of this.idIndex.entries()) {
      if (loc.kind !== 'sealed') continue;
      const entry = this.lookupLive(id);
      if (entry) {
        liveRows.push({ id, vector: entry.vector, payload: entry.payload });
      }
    }
    liveRows.sort((a, b) => (a.id < b.id ? -1 : 1));

    const newSegmentId = this.nextSegmentId;
    this.nextSegmentId = newSegmentId + 1;
    this.persistCollectionMeta();

    const ids = liveRows.map((r) => r.id);
    const flatVectors = new Float32Array(liveRows.length * this.config.dimension);
    const payloads: PayloadMap[] = [];
    liveRows.forEach((row, idx) => {
      payloads.push(row.payload);
      for (let d = 0; d < this.config.dimension; d++) {
        flatVectors[idx * this.config.dimension + d] = Math.fround(row.vector[d]);
      }
    });

    const writtenVec = this.disk.writeVectorsBinAtomic(
      NodeLayoutPaths.vectorsBin(this.name, newSegmentId),
      flatVectors
    );
    this.disk.writeJSONAtomic(NodeLayoutPaths.idsJson(this.name, newSegmentId), ids, true);
    this.disk.writeJSONAtomic(NodeLayoutPaths.payloadJson(this.name, newSegmentId), payloads, true);
    this.disk.writeJSONAtomic(NodeLayoutPaths.tombstonesJson(this.name, newSegmentId), [], true);

    const meta: SegmentMetaDocument = {
      formatVersion: STORAGE_FORMAT_VERSION,
      segmentId: newSegmentId,
      dimension: this.config.dimension,
      rowCount: liveRows.length,
      index: this.config.index,
      vectorsCrc32: writtenVec.crc32,
      idsCrc32: crc32String(JSON.stringify(ids)),
      payloadsCrc32: crc32String(JSON.stringify(payloads)),
      tombstonesCrc32: crc32String(JSON.stringify([])),
      vectorBytes: writtenVec.bytes,
    };
    this.disk.writeJSONAtomic(NodeLayoutPaths.segmentMeta(this.name, newSegmentId), meta, true);

    // Atomically replace MANIFEST segment list with the single compacted segment
    this.manifest = {
      formatVersion: STORAGE_FORMAT_VERSION,
      generation: this.manifest.generation + 1,
      segmentIds: liveRows.length > 0 ? [newSegmentId] : [],
      walEpoch: this.manifest.walEpoch + 1,
    };
    this.disk.writeJSONAtomic(NodeLayoutPaths.manifest(this.name), this.manifest, true);

    // Delete old obsolete segment directories from disk
    for (const oldId of previousSegmentIds) {
      this.disk.removePath(NodeLayoutPaths.segmentDir(this.name, oldId));
    }
    if (liveRows.length === 0) {
      this.disk.removePath(NodeLayoutPaths.segmentDir(this.name, newSegmentId));
    }

    const compactedSegment: SealedSegment = {
      id: newSegmentId,
      ids,
      vectors: flatVectors,
      payloads,
      tombstones: [],
      meta,
    };
    this.sealed = liveRows.length > 0 ? [compactedSegment] : [];
    this.tombstoneCount = 0;

    // Update idIndex rows to point to compacted segment
    for (let row = 0; row < ids.length; row++) {
      this.idIndex.set(ids[row], { kind: 'sealed', segmentId: newSegmentId, row });
    }

    this.rebuildHNSWIndexIfNeeded();

    return {
      compacted: true,
      previousSegmentIds,
      newSegmentId: liveRows.length > 0 ? newSegmentId : null,
      rowsBefore,
      rowsAfter: liveRows.length,
      tombstonesRemoved: tombstonesBefore + Math.max(0, rowsBefore - liveRows.length),
      bytesBefore,
      bytesAfter: liveRows.length > 0 ? writtenVec.bytes : 0,
      elapsedMs: performance.now() - t0,
    };
  }

  private persistCollectionMeta(): void {
    const collMeta: CollectionMetaDocument = {
      formatVersion: STORAGE_FORMAT_VERSION,
      config: this.config,
      nextSegmentId: this.nextSegmentId,
      nextRowId: 1,
    };
    this.disk.writeJSONAtomic(NodeLayoutPaths.collectionMeta(this.name), collMeta, true);
  }

  injectTornWALTail(): void {
    this.walRecords.push({
      kind: 'corruptedTail',
      rawBytes: '{"kind":"upsert","id":"torn-frame","vector":[0.5,TRUNCATED_POWER_LOSS',
      timestamp: Date.now(),
    });
    this.persistWAL(true);
  }

  prepareForClose(syncWAL: boolean): void {
    this.acceptingMutations = false;
    if (syncWAL) {
      this.syncWAL();
    }
  }

  getSnapshot(): CollectionSnapshot {
    return {
      name: this.name,
      config: { ...this.config },
      durability: this.durability,
      liveCount: this.idIndex.size,
      tombstoneCount: this.tombstoneCount,
      mutableCount: this.mutable.size,
      sealedSegments: this.sealed.map((seg) => {
        let liveRowCount = 0;
        for (let row = 0; row < seg.ids.length; row++) {
          const loc = this.idIndex.get(seg.ids[row]);
          if (loc && loc.kind === 'sealed' && loc.segmentId === seg.id && loc.row === row) {
            liveRowCount += 1;
          }
        }
        return {
          id: seg.id,
          rowCount: seg.ids.length,
          liveRowCount,
          tombstones: [...seg.tombstones],
          meta: { ...seg.meta },
        };
      }),
      manifest: { ...this.manifest, segmentIds: [...this.manifest.segmentIds] },
      walRecords: [...this.walRecords],
      unsyncedWalCount: this.walRecords.filter((r) => r.kind !== 'corruptedTail' && !r.synced).length,
      nextSegmentId: this.nextSegmentId,
      hasUnsealedData: this.hasUnsealedData,
      recoveryReport: { ...this.recoveryReport },
      hnswStats: this.hnsw ? this.hnsw.getStats() : undefined,
    };
  }
}

export class NodeCollkalDatabase {
  readonly config: DatabaseConfig;
  readonly storagePath: string;

  private readonly disk: NodeDiskStore;
  private collections: Map<string, NodeCollkalCollection>;
  private isClosed = false;

  private constructor(
    disk: NodeDiskStore,
    config: DatabaseConfig,
    collections: Map<string, NodeCollkalCollection>
  ) {
    this.disk = disk;
    this.storagePath = disk.rootPath;
    this.config = config;
    this.collections = collections;
  }

  static open(rootPath: string, config: DatabaseConfig = DEFAULT_DATABASE_CONFIG): NodeCollkalDatabase {
    if (config.compute === 'mlx') {
      throw new CollkalError(
        'backendUnavailable',
        'MLX compute backend is unavailable on Linux/Node.js; use cpu or auto.'
      );
    }

    const disk = new NodeDiskStore(rootPath);
    const dbMetaPath = NodeLayoutPaths.dbMeta();
    const catalogPath = NodeLayoutPaths.catalog();

    if (disk.exists(dbMetaPath)) {
      const meta = disk.readJSON<DatabaseMetaDocument>(dbMetaPath);
      if (!meta || meta.formatVersion !== STORAGE_FORMAT_VERSION) {
        throw new CollkalError('corrupted', `Invalid DB_META.json at ${disk.rootPath}`);
      }
      const catalog = disk.readJSON<CatalogDocument>(catalogPath);
      if (!catalog || catalog.formatVersion !== STORAGE_FORMAT_VERSION) {
        throw new CollkalError('corrupted', `Missing or invalid CATALOG.json at ${disk.rootPath}`);
      }

      const loaded = new Map<string, NodeCollkalCollection>();
      for (const name of Object.keys(catalog.collections)) {
        assertSafeCollectionName(name);
        const collMeta = disk.readJSON<CollectionMetaDocument>(
          NodeLayoutPaths.collectionMeta(name)
        );
        if (!collMeta || collMeta.formatVersion !== STORAGE_FORMAT_VERSION) {
          throw new CollkalError('corrupted', `Missing COLL_META.json for '${name}'`);
        }
        const collection = new NodeCollkalCollection({
          config: collMeta.config,
          durability: meta.config.durability,
          disk,
          mutableSegmentMaxPoints: meta.config.mutableSegmentMaxPoints,
          mutableSegmentMaxBytes: meta.config.mutableSegmentMaxBytes,
          nextSegmentId: collMeta.nextSegmentId,
        });
        loaded.set(name, collection);
      }

      return new NodeCollkalDatabase(disk, meta.config, loaded);
    }

    const dbMeta: DatabaseMetaDocument = {
      formatVersion: STORAGE_FORMAT_VERSION,
      config: { ...config },
    };
    const catalog: CatalogDocument = {
      formatVersion: STORAGE_FORMAT_VERSION,
      collections: {},
    };
    disk.writeJSONAtomic(dbMetaPath, dbMeta, true);
    disk.writeJSONAtomic(catalogPath, catalog, true);
    return new NodeCollkalDatabase(disk, { ...config }, new Map());
  }

  private ensureOpen(): void {
    if (this.isClosed) {
      throw new CollkalError('closed', 'Database is closed');
    }
  }

  updateDurability(durability: DurabilityLevel): void {
    this.ensureOpen();
    this.config.durability = durability;
    const dbMeta: DatabaseMetaDocument = {
      formatVersion: STORAGE_FORMAT_VERSION,
      config: { ...this.config },
    };
    this.disk.writeJSONAtomic(NodeLayoutPaths.dbMeta(), dbMeta, true);
  }

  createCollection(config: CollectionConfig): NodeCollkalCollection {
    this.ensureOpen();
    assertSafeCollectionName(config.name);
    if (this.collections.has(config.name)) {
      throw new CollkalError('collectionExists', `Collection '${config.name}' already exists`);
    }

    const collection = new NodeCollkalCollection({
      config,
      durability: this.config.durability,
      disk: this.disk,
      mutableSegmentMaxPoints: this.config.mutableSegmentMaxPoints,
      mutableSegmentMaxBytes: this.config.mutableSegmentMaxBytes,
      nextSegmentId: 1,
    });

    this.collections.set(config.name, collection);

    const collMeta: CollectionMetaDocument = {
      formatVersion: STORAGE_FORMAT_VERSION,
      config: collection.config,
      nextSegmentId: 1,
      nextRowId: 1,
    };
    this.disk.writeJSONAtomic(NodeLayoutPaths.collectionMeta(config.name), collMeta, true);

    const catalog = this.disk.readJSON<CatalogDocument>(NodeLayoutPaths.catalog()) ?? {
      formatVersion: STORAGE_FORMAT_VERSION,
      collections: {},
    };
    catalog.collections[config.name] = `collections/${config.name}`;
    this.disk.writeJSONAtomic(NodeLayoutPaths.catalog(), catalog, true);

    return collection;
  }

  dropCollection(name: string): void {
    this.ensureOpen();
    assertSafeCollectionName(name);
    const coll = this.collections.get(name);
    if (!coll) {
      throw new CollkalError('collectionNotFound', `Collection '${name}' not found`);
    }
    this.collections.delete(name);
    coll.prepareForClose(false);

    const catalog = this.disk.readJSON<CatalogDocument>(NodeLayoutPaths.catalog()) ?? {
      formatVersion: STORAGE_FORMAT_VERSION,
      collections: {},
    };
    delete catalog.collections[name];
    this.disk.writeJSONAtomic(NodeLayoutPaths.catalog(), catalog, true);
    this.disk.removePath(NodeLayoutPaths.collectionDir(name));
  }

  listCollections(): string[] {
    this.ensureOpen();
    return Array.from(this.collections.keys()).sort();
  }

  collection(name: string): NodeCollkalCollection {
    this.ensureOpen();
    assertSafeCollectionName(name);
    const coll = this.collections.get(name);
    if (!coll) {
      throw new CollkalError('collectionNotFound', `Collection '${name}' not found`);
    }
    return coll;
  }

  checkpoint(): void {
    this.ensureOpen();
    for (const coll of this.collections.values()) {
      coll.checkpoint();
    }
  }

  close(): void {
    if (this.isClosed) {
      throw new CollkalError('closed', 'Database is already closed');
    }
    for (const coll of this.collections.values()) {
      coll.prepareForClose(true);
    }
    this.isClosed = true;
    this.collections.clear();
  }

  listDiskFiles(): DiskFileEntry[] {
    return this.disk.listFiles();
  }

  clearDisk(): void {
    this.disk.clearAll();
  }

  getRuntimeInfo(): ServerRuntimeInfo {
    const mem = process.memoryUsage();
    return {
      nodeVersion: process.version,
      platform: process.platform,
      arch: process.arch,
      pid: process.pid,
      storageRoot: this.storagePath,
      uptimeSeconds: Math.round(process.uptime()),
      rssMB: Number((mem.rss / (1024 * 1024)).toFixed(1)),
    };
  }
}

export function seedInitialCollections(db: NodeCollkalDatabase): void {
  const existing = db.listCollections();
  if (existing.length > 0) return;

  // 1. Classic QuickStart 3D collection
  db.createCollection({
    name: 'documents',
    dimension: 3,
    metric: 'cosine',
    index: 'flat',
    normalizeVectors: true,
  });
  db.collection('documents').upsert([
    {
      id: 'intro',
      vector: [1, 0, 0],
      payload: plainToPayload({ title: 'Introduction', category: 'overview', year: 2026 }),
    },
    {
      id: 'guide',
      vector: [0.9, 0.1, 0],
      payload: plainToPayload({ title: 'User Guide', category: 'guides', year: 2026 }),
    },
    {
      id: 'api',
      vector: [0, 1, 0],
      payload: plainToPayload({ title: 'API Reference', category: 'reference', year: 2025 }),
    },
  ]);

  // 2. Semantic 64D Knowledge Base collection (HNSW indexed)
  db.createCollection({
    name: 'knowledge-base',
    dimension: SEMANTIC_EMBEDDING_DIM,
    metric: 'cosine',
    index: 'hnsw',
    normalizeVectors: true,
    hnsw: { m: 16, efConstruction: 100, efSearch: 48 },
  });
  const kb = db.collection('knowledge-base');
  kb.upsert(
    DEMO_KNOWLEDGE_CORPUS.map((doc) => ({
      id: doc.id,
      vector: embedTextToVector(`${doc.title} ${doc.body} ${doc.tags.join(' ')}`),
      payload: plainToPayload({
        title: doc.title,
        category: doc.category,
        year: doc.year,
        tags: doc.tags,
        body: doc.body,
      }),
    }))
  );
  kb.seal();
}

/**
 * Runs a real Node.js CPU benchmark comparing exact Flat scan vs HNSW graph search
 * and measuring true Recall@K against exact ground truth.
 */
export function runNodeBenchmark(config: BenchmarkConfig): BenchmarkResult {
  const vectorCount = Math.max(50, Math.min(5000, Math.floor(config.vectorCount)));
  const dimension = Math.max(4, Math.min(256, Math.floor(config.dimension)));
  const queriesCount = Math.max(5, Math.min(100, Math.floor(config.queries)));
  const k = Math.max(1, Math.min(50, Math.floor(config.k)));

  // Generate unit-normalized random Float32 dataset
  const dataset = new Float32Array(vectorCount * dimension);
  const ids: string[] = new Array(vectorCount);
  for (let i = 0; i < vectorCount; i++) {
    ids[i] = `v-${i}`;
    let normSq = 0;
    const off = i * dimension;
    for (let d = 0; d < dimension; d++) {
      const val = Math.random() * 2 - 1;
      dataset[off + d] = val;
      normSq += val * val;
    }
    const inv = normSq > 0 ? 1 / Math.sqrt(normSq) : 1;
    for (let d = 0; d < dimension; d++) {
      dataset[off + d] = Math.fround(dataset[off + d] * inv);
    }
  }

  // Build HNSW index and time it
  const hnsw = new HNSWIndex(dimension, config.metric, {
    m: config.m,
    efConstruction: config.efConstruction,
    efSearch: config.efSearch,
  });
  const buildT0 = performance.now();
  for (let i = 0; i < vectorCount; i++) {
    const off = i * dimension;
    hnsw.upsert(ids[i], dataset.subarray(off, off + dimension));
  }
  const hnswBuildMs = performance.now() - buildT0;

  // Generate queries
  const queries: Float32Array[] = [];
  for (let q = 0; q < queriesCount; q++) {
    const qv = new Float32Array(dimension);
    let normSq = 0;
    for (let d = 0; d < dimension; d++) {
      const val = Math.random() * 2 - 1;
      qv[d] = val;
      normSq += val * val;
    }
    const inv = normSq > 0 ? 1 / Math.sqrt(normSq) : 1;
    for (let d = 0; d < dimension; d++) qv[d] = Math.fround(qv[d] * inv);
    queries.push(qv);
  }

  const flatTimes: number[] = [];
  const hnswTimes: number[] = [];
  let totalRecall = 0;

  for (const qv of queries) {
    // Exact Flat scan
    const ft0 = performance.now();
    const flatScored: Array<{ id: string; dist: number }> = new Array(vectorCount);
    for (let i = 0; i < vectorCount; i++) {
      flatScored[i] = {
        id: ids[i],
        dist: VectorDistance.distanceSlice(qv, 0, dataset, i * dimension, dimension, config.metric),
      };
    }
    flatScored.sort((a, b) => a.dist - b.dist);
    const exactTopK = flatScored.slice(0, k);
    flatTimes.push(performance.now() - ft0);

    // HNSW search
    const ht0 = performance.now();
    const approxTopK = hnsw.search(qv, k, config.efSearch);
    hnswTimes.push(performance.now() - ht0);

    const exactSet = new Set(exactTopK.map((x) => x.id));
    let overlap = 0;
    for (const hit of approxTopK) {
      if (exactSet.has(hit.id)) overlap += 1;
    }
    totalRecall += overlap / k;
  }

  flatTimes.sort((a, b) => a - b);
  hnswTimes.sort((a, b) => a - b);

  const avg = (arr: number[]) => arr.reduce((s, v) => s + v, 0) / arr.length;
  const p95 = (arr: number[]) => arr[Math.min(arr.length - 1, Math.floor(arr.length * 0.95))];

  const flatAvgMs = avg(flatTimes);
  const hnswAvgMs = Math.max(0.001, avg(hnswTimes));

  return {
    config: { ...config, vectorCount, dimension, queries: queriesCount, k },
    hnswBuildMs: Number(hnswBuildMs.toFixed(2)),
    flatAvgMs: Number(flatAvgMs.toFixed(3)),
    flatP95Ms: Number(p95(flatTimes).toFixed(3)),
    flatQps: Math.round(1000 / Math.max(0.001, flatAvgMs)),
    hnswAvgMs: Number(hnswAvgMs.toFixed(3)),
    hnswP95Ms: Number(p95(hnswTimes).toFixed(3)),
    hnswQps: Math.round(1000 / hnswAvgMs),
    speedup: Number((flatAvgMs / hnswAvgMs).toFixed(2)),
    recallAtK: Number(((totalRecall / queriesCount) * 100).toFixed(2)),
    memoryEstimateKB: Math.round((vectorCount * dimension * 4 + vectorCount * config.m * 8) / 1024),
    nodeVersion: process.version,
  };
}
