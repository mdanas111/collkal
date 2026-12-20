import { crc32String } from '../engine/crc32';

export const SEMANTIC_EMBEDDING_DIM = 64;

const STOP_WORDS = new Set([
  'the', 'and', 'for', 'with', 'that', 'this', 'from', 'into', 'are', 'was',
  'were', 'has', 'have', 'had', 'not', 'but', 'can', 'will', 'all', 'any',
  'use', 'using', 'used', 'how', 'does', 'what', 'when', 'where', 'why',
]);

/**
 * Deterministic local text-to-vector feature hashing embedder (64D L2-normalized).
 * Combines weighted word tokens, bigrams, and character trigrams so semantically
 * overlapping technical queries retrieve matching documents without external APIs.
 */
export function embedTextToVector(text: string, dimension = SEMANTIC_EMBEDDING_DIM): number[] {
  const vec = new Float32Array(dimension);
  const normalized = text.toLowerCase().replace(/[^a-z0-9\s-]/g, ' ');
  const tokens = normalized
    .split(/\s+/)
    .map((t) => t.trim())
    .filter((t) => t.length >= 2 && !STOP_WORDS.has(t));

  const addFeature = (feature: string, weight: number) => {
    const hash = crc32String(feature);
    const bucket = hash % dimension;
    const sign = ((hash >>> 16) & 1) === 0 ? 1 : -1;
    vec[bucket] = Math.fround(vec[bucket] + sign * weight);
  };

  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    addFeature(`w:${tok}`, 2.4);

    // Stem-like prefix for morphological overlap (e.g. compact/compaction, search/searching)
    if (tok.length >= 5) {
      addFeature(`p:${tok.slice(0, 5)}`, 1.4);
    }

    // Character trigrams
    if (tok.length >= 3) {
      for (let c = 0; c <= tok.length - 3; c++) {
        addFeature(`c3:${tok.slice(c, c + 3)}`, 0.45);
      }
    }

    // Word bigrams
    if (i + 1 < tokens.length) {
      addFeature(`bg:${tok}_${tokens[i + 1]}`, 1.2);
    }
  }

  // Fallback for empty/very short queries
  let normSq = 0;
  for (let i = 0; i < dimension; i++) {
    normSq += vec[i] * vec[i];
  }
  if (normSq === 0) {
    vec[0] = 1;
    return Array.from(vec);
  }

  const invNorm = 1 / Math.sqrt(normSq);
  const out: number[] = new Array(dimension);
  for (let i = 0; i < dimension; i++) {
    out[i] = Math.fround(vec[i] * invNorm);
  }
  return out;
}

export interface DemoKnowledgeDoc {
  id: string;
  title: string;
  category: string;
  year: number;
  tags: string[];
  body: string;
}

export const DEMO_KNOWLEDGE_CORPUS: DemoKnowledgeDoc[] = [
  {
    id: 'wal-recovery',
    title: 'Write-Ahead Log Crash Recovery and Torn Tails',
    category: 'storage',
    year: 2026,
    tags: ['wal', 'durability', 'crc32'],
    body: 'Every upsert and delete appends a CRC-32 framed WAL record before mutating memory. On reopen, incomplete torn tail frames are truncated safely and valid post-seal records replay cleanly.',
  },
  {
    id: 'segment-sealing',
    title: 'Immutable Sealed Segments and MANIFEST Publish',
    category: 'storage',
    year: 2026,
    tags: ['segments', 'manifest', 'binary'],
    body: 'Checkpointing flushes the mutable overlay into immutable VECTORS.bin and metadata files, atomically updates MANIFEST.json with fsync, and reclaims the write-ahead log.',
  },
  {
    id: 'compaction-tombstones',
    title: 'Segment Compaction and Tombstone Reclamation',
    category: 'storage',
    year: 2026,
    tags: ['compaction', 'tombstones', 'gc'],
    body: 'Compaction merges multiple sealed segments into a single compact binary file, stripping superseded updates and deleted tombstone rows to shrink disk footprint and speed up scans.',
  },
  {
    id: 'hnsw-graph-search',
    title: 'HNSW Approximate Nearest-Neighbor Graph Traversal',
    category: 'indexing',
    year: 2026,
    tags: ['hnsw', 'ann', 'graph'],
    body: 'Hierarchical Navigable Small World graphs connect vectors across logarithmic layers. Queries descend greedily from upper layers to layer zero and run beam search bounded by efSearch for millisecond latency.',
  },
  {
    id: 'flat-exact-scan',
    title: 'Exact Flat Index Brute-Force Vector Scan',
    category: 'indexing',
    year: 2025,
    tags: ['flat', 'exact', 'recall'],
    body: 'Flat scanning computes exact pairwise Float32 distances against every live vector across sealed segments and the mutable overlay, guaranteeing 100 percent recall with zero index build overhead.',
  },
  {
    id: 'cosine-l2-metrics',
    title: 'Distance Metrics: Cosine, Euclidean L2, and Inner Product',
    category: 'math',
    year: 2025,
    tags: ['cosine', 'l2', 'dot-product'],
    body: 'All metrics normalize ranking so smaller distance means closer. Cosine uses 1 minus cosine similarity, inner product negates the dot product, and L2 computes Euclidean vector length.',
  },
  {
    id: 'crc32-integrity',
    title: 'IEEE CRC-32 Checksums for Binary Vector Files',
    category: 'storage',
    year: 2025,
    tags: ['crc32', 'checksum', 'integrity'],
    body: 'Each binary VECTORS.bin file ends with a 4-byte IEEE CRC-32 trailer verified against SEGMENT_META.json on open so bit flips or partial writes fail closed immediately.',
  },
  {
    id: 'durability-levels',
    title: 'Strict, Balanced, and Relaxed Fsync Policies',
    category: 'storage',
    year: 2026,
    tags: ['fsync', 'durability', 'latency'],
    body: 'Strict durability calls fsync on every write batch, balanced groups fsyncs by record count or byte thresholds, and relaxed defers fsync until checkpoint or clean database close.',
  },
  {
    id: 'metadata-filtering',
    title: 'Structured Payload Metadata Filtering During Search',
    category: 'query',
    year: 2026,
    tags: ['filter', 'payload', 'query'],
    body: 'Combine vector similarity queries with structured payload predicates like equals, numeric comparisons, and tag containment using AND or OR combinators before ranking top-k hits.',
  },
  {
    id: 'nodejs-rest-server',
    title: 'Embedded Node.js REST API and File Confinement',
    category: 'runtime',
    year: 2026,
    tags: ['nodejs', 'express', 'api'],
    body: 'Running Collkal inside Node.js exposes a local HTTP API backed by real disk files, strict collection name validation, and confined filesystem paths for safe multi-client access.',
  },
  {
    id: 'multi-segment-merge',
    title: 'Multi-Segment Top-K Merge and Last-Write-Wins Semantics',
    category: 'query',
    year: 2025,
    tags: ['merge', 'topk', 'mvcc'],
    body: 'Queries gather local top-k candidates from each sealed segment and the mutable overlay, skipping tombstoned or superseded rows via the live ID index before merging globally.',
  },
  {
    id: 'vector-normalization',
    title: 'L2 Unit-Length Normalization for Angular Similarity',
    category: 'math',
    year: 2025,
    tags: ['normalization', 'cosine', 'float32'],
    body: 'Enabling normalizeVectors divides every inserted vector and query vector by its Euclidean norm, rejecting zero vectors and aligning inner product with cosine ranking.',
  },
];
