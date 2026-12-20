import fs from 'node:fs';
import path from 'node:path';
import { crc32Bytes, formatHexCrc32 } from '../engine/crc32';
import { DiskFileEntry, CollkalError } from '../shared/types';

const SAFE_NAME_RE = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/;

export function assertSafeCollectionName(name: string): void {
  if (!SAFE_NAME_RE.test(name) || name.includes('..')) {
    throw new CollkalError(
      'invalidArgument',
      'Collection name must start with alphanumeric and contain only letters, digits, ".", "_", or "-" (max 128 chars).'
    );
  }
}

/**
 * Confined Node.js filesystem store replicating Collkal's atomic writes,
 * binary VECTORS.bin with 4-byte IEEE CRC-32 trailer, and real fsync.
 */
export class NodeDiskStore {
  readonly rootPath: string;

  constructor(rootPath: string) {
    this.rootPath = path.resolve(rootPath);
    fs.mkdirSync(this.rootPath, { recursive: true });
  }

  resolveSafe(relPath: string): string {
    const cleanRel = relPath.replace(/^\/+/, '');
    const resolved = path.resolve(this.rootPath, cleanRel);
    if (resolved !== this.rootPath && !resolved.startsWith(this.rootPath + path.sep)) {
      throw new CollkalError('invalidArgument', `Refused path outside database root: ${relPath}`);
    }
    return resolved;
  }

  exists(relPath: string): boolean {
    return fs.existsSync(this.resolveSafe(relPath));
  }

  ensureDir(relPath: string): void {
    fs.mkdirSync(this.resolveSafe(relPath), { recursive: true });
  }

  readJSON<T>(relPath: string): T | null {
    const full = this.resolveSafe(relPath);
    if (!fs.existsSync(full)) return null;
    try {
      const raw = fs.readFileSync(full, 'utf8');
      return JSON.parse(raw) as T;
    } catch (err) {
      throw new CollkalError(
        'corrupted',
        `Failed to parse JSON file ${relPath}: ${err instanceof Error ? err.message : String(err)}`
      );
    }
  }

  writeJSONAtomic(relPath: string, value: unknown, sync = true): void {
    const full = this.resolveSafe(relPath);
    fs.mkdirSync(path.dirname(full), { recursive: true });
    const tmp = `${full}.tmp.${process.pid}.${Date.now()}`;
    const payload = JSON.stringify(value, null, 2);

    const fd = fs.openSync(tmp, 'w');
    try {
      fs.writeFileSync(fd, payload, 'utf8');
      if (sync) {
        fs.fsyncSync(fd);
      }
    } finally {
      fs.closeSync(fd);
    }
    fs.renameSync(tmp, full);
  }

  /**
   * Writes binary Float32 little-endian vectors followed by a 4-byte IEEE CRC-32 trailer.
   */
  writeVectorsBinAtomic(relPath: string, vectors: Float32Array): { crc32: number; bytes: number } {
    const full = this.resolveSafe(relPath);
    fs.mkdirSync(path.dirname(full), { recursive: true });

    const dataBytes = vectors.length * 4;
    const buf = Buffer.allocUnsafe(dataBytes + 4);
    for (let i = 0; i < vectors.length; i++) {
      buf.writeFloatLE(vectors[i], i * 4);
    }
    const crc = crc32Bytes(new Uint8Array(buf.buffer, buf.byteOffset, dataBytes));
    buf.writeUInt32LE(crc >>> 0, dataBytes);

    const tmp = `${full}.tmp.${process.pid}.${Date.now()}`;
    const fd = fs.openSync(tmp, 'w');
    try {
      fs.writeSync(fd, buf, 0, buf.length, 0);
      fs.fsyncSync(fd);
    } finally {
      fs.closeSync(fd);
    }
    fs.renameSync(tmp, full);

    return { crc32: crc >>> 0, bytes: buf.length };
  }

  /**
   * Reads binary VECTORS.bin and verifies its 4-byte IEEE CRC-32 trailer.
   */
  readVectorsBin(relPath: string, expectedCrc32: number, expectedFloats: number): Float32Array {
    const full = this.resolveSafe(relPath);
    if (!fs.existsSync(full)) {
      throw new CollkalError('corrupted', `Missing binary segment file ${relPath}`);
    }
    const buf = fs.readFileSync(full);
    const expectedBytes = expectedFloats * 4 + 4;
    if (buf.length !== expectedBytes) {
      throw new CollkalError(
        'corrupted',
        `Binary file ${relPath} size mismatch: expected ${expectedBytes} bytes, got ${buf.length}`
      );
    }

    const dataBytes = expectedFloats * 4;
    const trailerCrc = buf.readUInt32LE(dataBytes) >>> 0;
    const actualCrc = crc32Bytes(new Uint8Array(buf.buffer, buf.byteOffset, dataBytes)) >>> 0;

    if (actualCrc !== trailerCrc || actualCrc !== (expectedCrc32 >>> 0)) {
      throw new CollkalError(
        'corrupted',
        `CRC-32 mismatch on ${relPath}: computed ${formatHexCrc32(actualCrc)}, trailer ${formatHexCrc32(trailerCrc)}, meta ${formatHexCrc32(expectedCrc32)}`
      );
    }

    const floats = new Float32Array(expectedFloats);
    for (let i = 0; i < expectedFloats; i++) {
      floats[i] = buf.readFloatLE(i * 4);
    }
    return floats;
  }

  writeWALFile(relPath: string, lines: string[], sync: boolean): void {
    const full = this.resolveSafe(relPath);
    fs.mkdirSync(path.dirname(full), { recursive: true });
    const content = lines.length > 0 ? `${lines.join('\n')}\n` : '';
    const fd = fs.openSync(full, 'w');
    try {
      fs.writeFileSync(fd, content, 'utf8');
      if (sync) {
        fs.fsyncSync(fd);
      }
    } finally {
      fs.closeSync(fd);
    }
  }

  readWALLines(relPath: string): string[] {
    const full = this.resolveSafe(relPath);
    if (!fs.existsSync(full)) return [];
    const raw = fs.readFileSync(full, 'utf8');
    return raw
      .split('\n')
      .map((line) => line.trim())
      .filter((line) => line.length > 0);
  }

  fsyncFile(relPath: string): void {
    const full = this.resolveSafe(relPath);
    if (!fs.existsSync(full)) return;
    const fd = fs.openSync(full, 'r+');
    try {
      fs.fsyncSync(fd);
    } finally {
      fs.closeSync(fd);
    }
  }

  removePath(relPath: string): void {
    const full = this.resolveSafe(relPath);
    if (fs.existsSync(full)) {
      fs.rmSync(full, { recursive: true, force: true });
    }
  }

  removeUnlistedSegmentDirs(segmentsRelDir: string, liveSegmentIds: Set<number>): number {
    const full = this.resolveSafe(segmentsRelDir);
    if (!fs.existsSync(full)) return 0;
    let removed = 0;
    for (const entry of fs.readdirSync(full, { withFileTypes: true })) {
      if (!entry.isDirectory()) continue;
      const match = /^seg-(\d+)$/.exec(entry.name);
      if (!match) continue;
      const segId = Number.parseInt(match[1], 10);
      if (!liveSegmentIds.has(segId)) {
        fs.rmSync(path.join(full, entry.name), { recursive: true, force: true });
        removed += 1;
      }
    }
    return removed;
  }

  removeLeftoverTmpFiles(relDir: string): number {
    const full = this.resolveSafe(relDir);
    if (!fs.existsSync(full)) return 0;
    let removed = 0;
    const walk = (dir: string) => {
      for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
        const p = path.join(dir, entry.name);
        if (entry.isDirectory()) {
          walk(p);
        } else if (entry.name.includes('.tmp.')) {
          fs.rmSync(p, { force: true });
          removed += 1;
        }
      }
    };
    walk(full);
    return removed;
  }

  listFiles(): DiskFileEntry[] {
    const entries: DiskFileEntry[] = [];
    const walk = (dir: string) => {
      if (!fs.existsSync(dir)) return;
      const items = fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) =>
        a.name < b.name ? -1 : a.name > b.name ? 1 : 0
      );
      for (const item of items) {
        const full = path.join(dir, item.name);
        if (item.isDirectory()) {
          walk(full);
          continue;
        }
        const rel = path.relative(this.rootPath, full).split(path.sep).join('/');
        const stat = fs.statSync(full);
        const isBinary = rel.endsWith('.bin');

        let content: string;
        if (isBinary) {
          const buf = fs.readFileSync(full);
          const previewBytes = buf.subarray(0, Math.min(buf.length, 64));
          const hex = Array.from(previewBytes)
            .map((b) => b.toString(16).toUpperCase().padStart(2, '0'))
            .join(' ');
          const trailerHex =
            buf.length >= 4 ? formatHexCrc32(buf.readUInt32LE(buf.length - 4)) : 'n/a';
          const floatCount = Math.max(0, Math.floor((buf.length - 4) / 4));
          content = [
            `Binary Float32LE Vector Segment`,
            `Total size: ${buf.length} bytes (${floatCount} float32 values + 4-byte CRC-32 trailer)`,
            `CRC-32 trailer: ${trailerHex}`,
            `First ${previewBytes.length} bytes (hex):`,
            hex,
          ].join('\n');
        } else {
          const raw = fs.readFileSync(full, 'utf8');
          content =
            raw.length > 16_000
              ? `${raw.slice(0, 16_000)}\n\n... [truncated ${raw.length - 16_000} chars]`
              : raw;
        }

        entries.push({ path: rel, bytes: stat.size, isBinary, content });
      }
    };

    walk(this.rootPath);
    return entries;
  }

  clearAll(): void {
    if (fs.existsSync(this.rootPath)) {
      for (const entry of fs.readdirSync(this.rootPath)) {
        fs.rmSync(path.join(this.rootPath, entry), { recursive: true, force: true });
      }
    }
  }
}

export const NodeLayoutPaths = {
  dbMeta: () => 'DB_META.json',
  catalog: () => 'CATALOG.json',
  collectionDir: (name: string) => `collections/${name}`,
  collectionMeta: (name: string) => `collections/${name}/COLL_META.json`,
  manifest: (name: string) => `collections/${name}/MANIFEST.json`,
  walLog: (name: string) => `collections/${name}/wal/wal.log`,
  segmentsDir: (name: string) => `collections/${name}/segments`,
  segmentDir: (name: string, segmentId: number) =>
    `collections/${name}/segments/seg-${String(segmentId).padStart(6, '0')}`,
  vectorsBin: (name: string, segmentId: number) =>
    `collections/${name}/segments/seg-${String(segmentId).padStart(6, '0')}/VECTORS.bin`,
  idsJson: (name: string, segmentId: number) =>
    `collections/${name}/segments/seg-${String(segmentId).padStart(6, '0')}/IDS.json`,
  payloadJson: (name: string, segmentId: number) =>
    `collections/${name}/segments/seg-${String(segmentId).padStart(6, '0')}/PAYLOAD.json`,
  tombstonesJson: (name: string, segmentId: number) =>
    `collections/${name}/segments/seg-${String(segmentId).padStart(6, '0')}/TOMBSTONES.json`,
  segmentMeta: (name: string, segmentId: number) =>
    `collections/${name}/segments/seg-${String(segmentId).padStart(6, '0')}/SEGMENT_META.json`,
};
