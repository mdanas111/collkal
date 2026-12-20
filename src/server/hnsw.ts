import { VectorDistance } from '../engine/distance';
import { DistanceMetric, HNSWParams, PointID } from '../shared/types';

interface HNSWNode {
  id: PointID;
  vector: Float32Array;
  level: number;
  neighbors: number[][]; // level -> array of node indices
  deleted: boolean;
}

interface Candidate {
  idx: number;
  dist: number;
}

/**
 * Pure TypeScript Hierarchical Navigable Small World (HNSW) approximate
 * nearest-neighbor graph index for Node.js Collkal.
 */
export class HNSWIndex {
  readonly metric: DistanceMetric;
  readonly dimension: number;
  readonly m: number;
  readonly maxM0: number;
  readonly efConstruction: number;
  readonly efSearch: number;
  private readonly levelMult: number;

  private nodes: HNSWNode[] = [];
  private idToIdx: Map<PointID, number> = new Map();
  private entryPoint: number = -1;
  private maxLevel: number = -1;

  constructor(dimension: number, metric: DistanceMetric, params: HNSWParams) {
    this.dimension = dimension;
    this.metric = metric;
    this.m = Math.max(4, Math.min(64, params.m));
    this.maxM0 = this.m * 2;
    this.efConstruction = Math.max(16, Math.min(512, params.efConstruction));
    this.efSearch = Math.max(8, Math.min(512, params.efSearch));
    this.levelMult = 1 / Math.log(this.m);
  }

  private randomLevel(): number {
    const r = Math.max(1e-9, Math.random());
    return Math.floor(-Math.log(r) * this.levelMult);
  }

  private distToNode(vec: ArrayLike<number>, nodeIdx: number): number {
    return VectorDistance.distanceSlice(vec, 0, this.nodes[nodeIdx].vector, 0, this.dimension, this.metric);
  }

  upsert(id: PointID, vector: ArrayLike<number>): void {
    const existing = this.idToIdx.get(id);
    if (existing !== undefined) {
      this.nodes[existing].deleted = true;
      this.idToIdx.delete(id);
    }

    const level = this.randomLevel();
    const idx = this.nodes.length;
    const f32 = new Float32Array(this.dimension);
    for (let i = 0; i < this.dimension; i++) {
      f32[i] = vector[i];
    }

    const neighbors: number[][] = Array.from({ length: level + 1 }, () => []);
    this.nodes.push({ id, vector: f32, level, neighbors, deleted: false });
    this.idToIdx.set(id, idx);

    if (this.entryPoint === -1) {
      this.entryPoint = idx;
      this.maxLevel = level;
      return;
    }

    let currObj = this.entryPoint;
    let currDist = this.distToNode(f32, currObj);

    // Phase 1: Greedy descent from top level down to level + 1
    for (let lc = this.maxLevel; lc > level; lc--) {
      let changed = true;
      while (changed) {
        changed = false;
        const nbrs = this.nodes[currObj].neighbors[lc];
        if (!nbrs) break;
        for (let i = 0; i < nbrs.length; i++) {
          const nIdx = nbrs[i];
          const d = this.distToNode(f32, nIdx);
          if (d < currDist) {
            currDist = d;
            currObj = nIdx;
            changed = true;
          }
        }
      }
    }

    // Phase 2: Search and link on layers min(level, maxLevel) down to 0
    const startLayer = Math.min(level, this.maxLevel);
    for (let lc = startLayer; lc >= 0; lc--) {
      const candidates = this.searchLayer(f32, currObj, this.efConstruction, lc);
      const maxLinks = lc === 0 ? this.maxM0 : this.m;
      const selected = candidates.slice(0, maxLinks);

      this.nodes[idx].neighbors[lc] = selected.map((c) => c.idx);

      for (const cand of selected) {
        const nbrList = this.nodes[cand.idx].neighbors[lc];
        nbrList.push(idx);
        if (nbrList.length > maxLinks) {
          // Prune farthest neighbor
          const scored = nbrList.map((nIdx) => ({
            nIdx,
            d: VectorDistance.distanceSlice(
              this.nodes[cand.idx].vector,
              0,
              this.nodes[nIdx].vector,
              0,
              this.dimension,
              this.metric
            ),
          }));
          scored.sort((a, b) => a.d - b.d);
          this.nodes[cand.idx].neighbors[lc] = scored.slice(0, maxLinks).map((s) => s.nIdx);
        }
      }

      if (candidates.length > 0) {
        currObj = candidates[0].idx;
      }
    }

    if (level > this.maxLevel) {
      this.maxLevel = level;
      this.entryPoint = idx;
    }
  }

  delete(id: PointID): void {
    const idx = this.idToIdx.get(id);
    if (idx !== undefined) {
      this.nodes[idx].deleted = true;
      this.idToIdx.delete(id);
    }
  }

  clear(): void {
    this.nodes = [];
    this.idToIdx.clear();
    this.entryPoint = -1;
    this.maxLevel = -1;
  }

  private searchLayer(
    query: ArrayLike<number>,
    entryIdx: number,
    ef: number,
    layer: number
  ): Candidate[] {
    const visited = new Uint8Array(this.nodes.length);
    visited[entryIdx] = 1;

    const entryDist = this.distToNode(query, entryIdx);
    // Candidates sorted ascending (smallest distance first)
    const candidates: Candidate[] = [{ idx: entryIdx, dist: entryDist }];
    // Best results sorted ascending, capped at ef
    const results: Candidate[] = [{ idx: entryIdx, dist: entryDist }];

    while (candidates.length > 0) {
      const current = candidates.shift()!;
      const worstResultDist = results[results.length - 1].dist;
      if (current.dist > worstResultDist && results.length >= ef) {
        break;
      }

      const nbrs = this.nodes[current.idx].neighbors[layer];
      if (!nbrs) continue;

      for (let i = 0; i < nbrs.length; i++) {
        const nIdx = nbrs[i];
        if (visited[nIdx]) continue;
        visited[nIdx] = 1;

        const d = this.distToNode(query, nIdx);
        const currentWorst = results[results.length - 1].dist;

        if (d < currentWorst || results.length < ef) {
          insertSorted(candidates, { idx: nIdx, dist: d });
          insertSorted(results, { idx: nIdx, dist: d });
          if (results.length > ef) {
            results.pop();
          }
        }
      }
    }

    return results;
  }

  search(
    query: ArrayLike<number>,
    k: number,
    efOverride?: number,
    predicate?: (id: PointID) => boolean
  ): Array<{ id: PointID; distance: number }> {
    if (this.entryPoint === -1 || this.idToIdx.size === 0) return [];

    let currObj = this.entryPoint;
    let currDist = this.distToNode(query, currObj);

    for (let lc = this.maxLevel; lc >= 1; lc--) {
      let changed = true;
      while (changed) {
        changed = false;
        const nbrs = this.nodes[currObj].neighbors[lc];
        if (!nbrs) break;
        for (let i = 0; i < nbrs.length; i++) {
          const nIdx = nbrs[i];
          const d = this.distToNode(query, nIdx);
          if (d < currDist) {
            currDist = d;
            currObj = nIdx;
            changed = true;
          }
        }
      }
    }

    // Expand ef when a metadata filter is active so enough matching nodes are retrieved
    const baseEf = efOverride && efOverride >= k ? efOverride : Math.max(this.efSearch, k);
    const effectiveEf = predicate ? Math.min(this.nodes.length, Math.max(baseEf * 4, k * 8)) : baseEf;

    const candidates = this.searchLayer(query, currObj, effectiveEf, 0);
    const out: Array<{ id: PointID; distance: number }> = [];
    for (const c of candidates) {
      const node = this.nodes[c.idx];
      if (node.deleted) continue;
      if (predicate && !predicate(node.id)) continue;
      out.push({ id: node.id, distance: c.dist });
      if (out.length >= k) break;
    }

    out.sort((a, b) => (a.distance !== b.distance ? a.distance - b.distance : a.id < b.id ? -1 : 1));
    return out;
  }

  getStats() {
    return {
      nodeCount: this.idToIdx.size,
      maxLevel: Math.max(0, this.maxLevel),
      m: this.m,
      efConstruction: this.efConstruction,
      efSearch: this.efSearch,
    };
  }
}

function insertSorted(arr: Candidate[], item: Candidate): void {
  let lo = 0;
  let hi = arr.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (arr[mid].dist < item.dist) lo = mid + 1;
    else hi = mid;
  }
  arr.splice(lo, 0, item);
}
