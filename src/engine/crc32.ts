/**
 * IEEE CRC-32 (ISO 3309 / ITU-T V.42), matching zlib crc32.
 * Check vector: "123456789" -> 0xCBF43926.
 */
const CRC32_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[i] = c >>> 0;
  }
  return table;
})();

const textEncoder = new TextEncoder();

export function crc32Bytes(bytes: Uint8Array, initial = 0): number {
  let crc = (initial ^ 0xffffffff) >>> 0;
  for (let i = 0; i < bytes.length; i++) {
    crc = CRC32_TABLE[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

export function crc32String(text: string): number {
  return crc32Bytes(textEncoder.encode(text));
} 

export function crc32Float32(values: Float32Array): number {
  return crc32Bytes(new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
}

export function formatHexCrc32(crc: number): string {
  return `0x${(crc >>> 0).toString(16).toUpperCase().padStart(8, '0')}`;
}
