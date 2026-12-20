import { COLLKAL_LIMITS, CollkalError, DistanceMetric, PointID } from '../shared/types';

const utf8Encoder = new TextEncoder();

export const VectorValidation = {
  requirePointID(id: PointID): void {
    if (!id || id.length === 0) {
      throw new CollkalError('invalidPointID', 'Point ID must not be empty');
    }
    const byteLen = utf8Encoder.encode(id).length;
    if (byteLen > COLLKAL_LIMITS.maxPointIDUTF8ByteCount) {
      throw new CollkalError(
        'invalidPointID',
        `Point ID exceeds ${COLLKAL_LIMITS.maxPointIDUTF8ByteCount} UTF-8 bytes`
      );
    }
  },

  requireCollectionName(name: string): void {
    if (!name || name.trim().length === 0) {
      throw new CollkalError('invalidArgument', 'Collection name must not be empty');
    }
    if (name.includes('/') || name.includes('..')) {
      throw new CollkalError('invalidArgument', 'Collection name cannot contain path separators');
    }
    const byteLen = utf8Encoder.encode(name).length;
    if (byteLen > COLLKAL_LIMITS.maxCollectionNameUTF8ByteCount) {
      throw new CollkalError(
        'invalidArgument',
        `Collection name exceeds ${COLLKAL_LIMITS.maxCollectionNameUTF8ByteCount} UTF-8 bytes`
      );
    }
  },

  requireDimension(vector: number[], expected: number): void {
    if (vector.length !== expected) {
      throw new CollkalError(
        'invalidDimension',
        `Expected vector dimension ${expected}, got ${vector.length}`
      );
    }
    for (let i = 0; i < vector.length; i++) {
      if (!Number.isFinite(vector[i])) {
        throw new CollkalError('invalidArgument', `Vector component at index ${i} must be finite`);
      }
    }
  },

  normalized(vector: number[]): number[] {
    let sumSquares = 0;
    for (let i = 0; i < vector.length; i++) {
      const x = Math.fround(vector[i]);
      sumSquares = Math.fround(sumSquares + Math.fround(x * x));
    }
    const norm = Math.fround(Math.sqrt(sumSquares));
    if (norm === 0) {
      throw new CollkalError(
        'zeroVectorNotAllowed',
        'Zero vector cannot be L2-normalized when normalizeVectors is enabled'
      );
    }
    return vector.map((x) => Math.fround(Math.fround(x) / norm));
  },
};

/**
 * Reference pairwise distance math for Collkal dense Float32 vectors.
 * Every metric uses smaller = closer.
 */
export const VectorDistance = {
  distance(a: ArrayLike<number>, b: ArrayLike<number>, metric: DistanceMetric): number {
    if (a.length !== b.length) {
      throw new CollkalError(
        'invalidArgument',
        `Vector length mismatch: ${a.length} vs ${b.length}`
      );
    }
    return VectorDistance.distanceSlice(a, 0, b, 0, a.length, metric);
  },

  distanceSlice(
    a: ArrayLike<number>,
    aOffset: number,
    b: ArrayLike<number>,
    bOffset: number,
    dim: number,
    metric: DistanceMetric
  ): number {
    switch (metric) {
      case 'l2':
        return Math.fround(Math.sqrt(l2Squared(a, aOffset, b, bOffset, dim)));
      case 'l2Squared':
        return l2Squared(a, aOffset, b, bOffset, dim);
      case 'innerProduct':
        return Math.fround(-dot(a, aOffset, b, bOffset, dim));
      case 'cosine':
        return cosineDistance(a, aOffset, b, bOffset, dim);
    }
  },
};

function dot(
  a: ArrayLike<number>,
  aOffset: number,
  b: ArrayLike<number>,
  bOffset: number,
  dim: number
): number {
  let sum = 0;
  for (let i = 0; i < dim; i++) {
    sum = Math.fround(sum + Math.fround(Math.fround(a[aOffset + i]) * Math.fround(b[bOffset + i])));
  }
  return sum;
}

function l2Squared(
  a: ArrayLike<number>,
  aOffset: number,
  b: ArrayLike<number>,
  bOffset: number,
  dim: number
): number {
  let sum = 0;
  for (let i = 0; i < dim; i++) {
    const d = Math.fround(Math.fround(a[aOffset + i]) - Math.fround(b[bOffset + i]));
    sum = Math.fround(sum + Math.fround(d * d));
  }
  return sum;
}

function cosineDistance(
  a: ArrayLike<number>,
  aOffset: number,
  b: ArrayLike<number>,
  bOffset: number,
  dim: number
): number {
  let dotSum = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < dim; i++) {
    const ai = Math.fround(a[aOffset + i]);
    const bi = Math.fround(b[bOffset + i]);
    dotSum = Math.fround(dotSum + Math.fround(ai * bi));
    normA = Math.fround(normA + Math.fround(ai * ai));
    normB = Math.fround(normB + Math.fround(bi * bi));
  }
  const denom = Math.fround(Math.fround(Math.sqrt(normA)) * Math.fround(Math.sqrt(normB)));
  if (denom === 0) {
    return 1;
  }
  return Math.fround(1 - Math.fround(dotSum / denom));
}
