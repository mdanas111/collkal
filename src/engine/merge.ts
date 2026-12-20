import { PointID, ScoredPoint } from '../shared/types';

/**
 * Merges per-segment exact top-k lists into a global top-k.
 * Smaller distance first; ties break by PointID ascending.
 */
export const MultiSegmentMerge = {
  topK(parts: ScoredPoint[][], k: number): ScoredPoint[] {
    if (k < 1) return [];
    const combined: ScoredPoint[] = [];
    for (const part of parts) {
      for (const item of part) {
        combined.push(item);
      }
    }

    combined.sort((a, b) => {
      if (a.distance !== b.distance) {
        return a.distance - b.distance;
      }
      return a.id < b.id ? -1 : a.id > b.id ? 1 : 0;
    });

    const seen = new Set<PointID>();
    const result: ScoredPoint[] = [];
    for (const hit of combined) {
      if (seen.has(hit.id)) continue;
      seen.add(hit.id);
      result.push(hit);
      if (result.length === k) break;
    }
    return result;
  },
};
