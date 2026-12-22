import { DistanceMetric } from '../shared/types';

/**
 * Minimal structural typings for the browser WebGPU API so the project compiles
 * cleanly under strict TypeScript without pulling in external @webgpu/types.
 */
interface GPUBufferLike {
  mapAsync(mode: number): Promise<void>;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

interface GPUCommandEncoderLike {
  beginComputePass(): {
    setPipeline(pipeline: unknown): void;
    setBindGroup(index: number, bindGroup: unknown): void;
    dispatchWorkgroups(x: number): void;
    end(): void;
  };
  copyBufferToBuffer(
    src: GPUBufferLike,
    srcOffset: number,
    dst: GPUBufferLike,
    dstOffset: number,
    size: number
  ): void;
  finish(): unknown;
}

interface GPUDeviceLike {
  limits: {
    maxStorageBufferBindingSize: number;
    maxBufferSize: number;
    maxComputeWorkgroupsPerDimension: number;
  };
  createShaderModule(descriptor: { code: string }): unknown;
  createComputePipeline(descriptor: {
    layout: 'auto';
    compute: { module: unknown; entryPoint: string };
  }): { getBindGroupLayout(index: number): unknown };
  createBuffer(descriptor: { size: number; usage: number }): GPUBufferLike;
  createBindGroup(descriptor: {
    layout: unknown;
    entries: Array<{ binding: number; resource: { buffer: GPUBufferLike } }>;
  }): unknown;
  createCommandEncoder(): GPUCommandEncoderLike;
  queue: {
    writeBuffer(buffer: GPUBufferLike, offset: number, data: ArrayBufferView): void;
    submit(commandBuffers: unknown[]): void;
  };
  destroy(): void;
}

interface GPUAdapterInfoLike {
  vendor?: string;
  architecture?: string;
  device?: string;
  description?: string;
}

interface GPUAdapterLike {
  info?: GPUAdapterInfoLike;
  requestAdapterInfo?: () => Promise<GPUAdapterInfoLike>;
  requestDevice(): Promise<GPUDeviceLike>;
}

interface NavigatorGPU {
  requestAdapter(options?: { powerPreference?: 'high-performance' | 'low-power' }): Promise<GPUAdapterLike | null>;
}

const GPU_BUFFER_USAGE = {
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
} as const;

const GPU_MAP_MODE_READ = 0x0001;

const METRIC_CODE: Record<DistanceMetric, number> = {
  l2: 0,
  l2Squared: 1,
  innerProduct: 2,
  cosine: 3,
};

const WGSL_BATCH_DISTANCE_SHADER = /* wgsl */ `
struct Params {
  count: u32,
  dim: u32,
  metric: u32,
  _pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> queryVec: array<f32>;
@group(0) @binding(2) var<storage, read> matrix: array<f32>;
@group(0) @binding(3) var<storage, read_write> outDistances: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let row = gid.x;
  if (row >= params.count) {
    return;
  }

  let base = row * params.dim;
  if (params.metric == 0u || params.metric == 1u) {
    var sum: f32 = 0.0;
    for (var d: u32 = 0u; d < params.dim; d = d + 1u) {
      let diff = queryVec[d] - matrix[base + d];
      sum = sum + diff * diff;
    }
    if (params.metric == 0u) {
      outDistances[row] = sqrt(sum);
    } else {
      outDistances[row] = sum;
    }
    return;
  }

  if (params.metric == 2u) {
    var dot: f32 = 0.0;
    for (var d: u32 = 0u; d < params.dim; d = d + 1u) {
      dot = dot + queryVec[d] * matrix[base + d];
    }
    outDistances[row] = -dot;
    return;
  }

  var dot: f32 = 0.0;
  var normA: f32 = 0.0;
  var normB: f32 = 0.0;
  for (var d: u32 = 0u; d < params.dim; d = d + 1u) {
    let a = queryVec[d];
    let b = matrix[base + d];
    dot = dot + a * b;
    normA = normA + a * a;
    normB = normB + b * b;
  }
  let denom = sqrt(normA) * sqrt(normB);
  if (denom == 0.0) {
    outDistances[row] = 1.0;
  } else {
    outDistances[row] = 1.0 - (dot / denom);
  }
}
`;

export interface WebGPUCapability {
  available: boolean;
  vendor: string;
  architecture: string;
  description: string;
  maxBufferMB: number;
  maxStorageBindingMB: number;
  maxWorkgroups: number;
  reason?: string;
}

export interface GpuBatchBenchmarkResult {
  backendUsed: 'webgpu' | 'cpu-fallback';
  adapterName: string;
  vectorCount: number;
  dimension: number;
  metric: DistanceMetric;
  cpuMs: number;
  gpuTotalMs: number;
  gpuUploadMs: number;
  gpuComputeAndReadMs: number;
  speedup: number;
  maxAbsDiff: number;
  topIndex: number;
  topDistance: number;
  fallbackReason?: string;
}

function getNavigatorGPU(): NavigatorGPU | null {
  if (typeof navigator === 'undefined') return null;
  const gpu = (navigator as Navigator & { gpu?: NavigatorGPU }).gpu;
  return gpu ?? null;
}

export async function probeWebGPU(): Promise<WebGPUCapability> {
  const gpu = getNavigatorGPU();
  if (!gpu) {
    return {
      available: false,
      vendor: 'Unavailable',
      architecture: '-',
      description: 'navigator.gpu is not exposed in this browser context',
      maxBufferMB: 0,
      maxStorageBindingMB: 0,
      maxWorkgroups: 0,
      reason: 'WebGPU requires a supported browser (Chrome/Edge 113+, Safari 18+) over HTTPS or localhost.',
    };
  }

  try {
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      return {
        available: false,
        vendor: 'Unavailable',
        architecture: '-',
        description: 'No compatible WebGPU hardware adapter found',
        maxBufferMB: 0,
        maxStorageBindingMB: 0,
        maxWorkgroups: 0,
        reason: 'Browser reported no active GPU adapter; falling back to CPU Float32 compute.',
      };
    }

    let info: GPUAdapterInfoLike = adapter.info ?? {};
    if (!info.vendor && !info.description && typeof adapter.requestAdapterInfo === 'function') {
      info = await adapter.requestAdapterInfo().catch(() => ({}));
    }

    const device = await adapter.requestDevice();
    const caps: WebGPUCapability = {
      available: true,
      vendor: info.vendor || 'WebGPU Device',
      architecture: info.architecture || 'GPU',
      description: info.description || info.device || 'Hardware-accelerated WGSL compute adapter',
      maxBufferMB: Math.round((device.limits.maxBufferSize / (1024 * 1024)) * 10) / 10,
      maxStorageBindingMB:
        Math.round((device.limits.maxStorageBufferBindingSize / (1024 * 1024)) * 10) / 10,
      maxWorkgroups: device.limits.maxComputeWorkgroupsPerDimension,
    };
    device.destroy();
    return caps;
  } catch (err) {
    return {
      available: false,
      vendor: 'Unavailable',
      architecture: '-',
      description: 'WebGPU initialization failed',
      maxBufferMB: 0,
      maxStorageBindingMB: 0,
      maxWorkgroups: 0,
      reason: err instanceof Error ? err.message : String(err),
    };
  }
}

export function computeBatchDistancesCPU(
  query: Float32Array,
  matrix: Float32Array,
  count: number,
  dim: number,
  metric: DistanceMetric
): Float32Array {
  const out = new Float32Array(count);
  for (let row = 0; row < count; row++) {
    const base = row * dim;
    if (metric === 'l2' || metric === 'l2Squared') {
      let sum = 0;
      for (let d = 0; d < dim; d++) {
        const diff = query[d] - matrix[base + d];
        sum += diff * diff;
      }
      out[row] = metric === 'l2' ? Math.sqrt(sum) : sum;
    } else if (metric === 'innerProduct') {
      let dot = 0;
      for (let d = 0; d < dim; d++) dot += query[d] * matrix[base + d];
      out[row] = -dot;
    } else {
      let dot = 0;
      let na = 0;
      let nb = 0;
      for (let d = 0; d < dim; d++) {
        const a = query[d];
        const b = matrix[base + d];
        dot += a * b;
        na += a * a;
        nb += b * b;
      }
      const denom = Math.sqrt(na) * Math.sqrt(nb);
      out[row] = denom === 0 ? 1 : 1 - dot / denom;
    }
  }
  return out;
}

export async function runGpuBatchBenchmark(params: {
  vectorCount: number;
  dimension: number;
  metric: DistanceMetric;
}): Promise<GpuBatchBenchmarkResult> {
  const count = Math.max(256, Math.min(200_000, Math.floor(params.vectorCount)));
  const dim = Math.max(4, Math.min(1024, Math.floor(params.dimension)));
  const metric = params.metric;

  // Deterministic pseudo-random Float32 dataset (reproducible across runs)
  let seed = 0x517cc1b7;
  const nextRand = (): number => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 0xffffffff - 0.5;
  };

  const matrix = new Float32Array(count * dim);
  for (let i = 0; i < matrix.length; i++) matrix[i] = nextRand();
  const query = new Float32Array(dim);
  for (let i = 0; i < dim; i++) query[i] = nextRand();

  const cpuStart = performance.now();
  const cpuDistances = computeBatchDistancesCPU(query, matrix, count, dim, metric);
  const cpuMs = Math.max(0.01, performance.now() - cpuStart);

  let topIndex = 0;
  let topDistance = cpuDistances[0] ?? 0;
  for (let i = 1; i < count; i++) {
    if (cpuDistances[i] < topDistance) {
      topDistance = cpuDistances[i];
      topIndex = i;
    }
  }

  const gpu = getNavigatorGPU();
  if (!gpu) {
    return {
      backendUsed: 'cpu-fallback',
      adapterName: 'CPU Float32 fallback (no WebGPU)',
      vectorCount: count,
      dimension: dim,
      metric,
      cpuMs: Number(cpuMs.toFixed(3)),
      gpuTotalMs: Number(cpuMs.toFixed(3)),
      gpuUploadMs: 0,
      gpuComputeAndReadMs: Number(cpuMs.toFixed(3)),
      speedup: 1,
      maxAbsDiff: 0,
      topIndex,
      topDistance: Number(topDistance.toFixed(6)),
      fallbackReason: 'WebGPU is not available in this browser; executed on CPU Float32 reference kernel.',
    };
  }

  let device: GPUDeviceLike | null = null;
  try {
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      return {
        backendUsed: 'cpu-fallback',
        adapterName: 'CPU Float32 fallback (no adapter)',
        vectorCount: count,
        dimension: dim,
        metric,
        cpuMs: Number(cpuMs.toFixed(3)),
        gpuTotalMs: Number(cpuMs.toFixed(3)),
        gpuUploadMs: 0,
        gpuComputeAndReadMs: Number(cpuMs.toFixed(3)),
        speedup: 1,
        maxAbsDiff: 0,
        topIndex,
        topDistance: Number(topDistance.toFixed(6)),
        fallbackReason: 'Browser returned no compatible WebGPU adapter.',
      };
    }

    const adapterName =
      adapter.info?.description || adapter.info?.vendor || 'WebGPU Hardware Adapter';
    device = await adapter.requestDevice();

    const shaderModule = device.createShaderModule({ code: WGSL_BATCH_DISTANCE_SHADER });
    const pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module: shaderModule, entryPoint: 'main' },
    });

    const uploadStart = performance.now();
    const paramsData = new Uint32Array([count, dim, METRIC_CODE[metric], 0]);
    const paramsBuffer = device.createBuffer({
      size: 16,
      usage: GPU_BUFFER_USAGE.UNIFORM | GPU_BUFFER_USAGE.COPY_DST,
    });
    const queryBuffer = device.createBuffer({
      size: query.byteLength,
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
    });
    const matrixBuffer = device.createBuffer({
      size: matrix.byteLength,
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_DST,
    });
    const outBuffer = device.createBuffer({
      size: count * 4,
      usage: GPU_BUFFER_USAGE.STORAGE | GPU_BUFFER_USAGE.COPY_SRC,
    });
    const readBuffer = device.createBuffer({
      size: count * 4,
      usage: GPU_BUFFER_USAGE.MAP_READ | GPU_BUFFER_USAGE.COPY_DST,
    });

    device.queue.writeBuffer(paramsBuffer, 0, paramsData);
    device.queue.writeBuffer(queryBuffer, 0, query);
    device.queue.writeBuffer(matrixBuffer, 0, matrix);
    const gpuUploadMs = performance.now() - uploadStart;

    const execStart = performance.now();
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: paramsBuffer } },
        { binding: 1, resource: { buffer: queryBuffer } },
        { binding: 2, resource: { buffer: matrixBuffer } },
        { binding: 3, resource: { buffer: outBuffer } },
      ],
    });

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(count / 64));
    pass.end();
    encoder.copyBufferToBuffer(outBuffer, 0, readBuffer, 0, count * 4);
    device.queue.submit([encoder.finish()]);

    await readBuffer.mapAsync(GPU_MAP_MODE_READ);
    const gpuDistances = new Float32Array(readBuffer.getMappedRange().slice(0));
    readBuffer.unmap();
    const gpuComputeAndReadMs = performance.now() - execStart;
    const gpuTotalMs = Math.max(0.01, gpuUploadMs + gpuComputeAndReadMs);

    let maxAbsDiff = 0;
    let gpuTopIdx = 0;
    let gpuTopDist = gpuDistances[0] ?? 0;
    for (let i = 0; i < count; i++) {
      const diff = Math.abs(gpuDistances[i] - cpuDistances[i]);
      if (diff > maxAbsDiff) maxAbsDiff = diff;
      if (gpuDistances[i] < gpuTopDist) {
        gpuTopDist = gpuDistances[i];
        gpuTopIdx = i;
      }
    }

    paramsBuffer.destroy();
    queryBuffer.destroy();
    matrixBuffer.destroy();
    outBuffer.destroy();
    readBuffer.destroy();

    return {
      backendUsed: 'webgpu',
      adapterName,
      vectorCount: count,
      dimension: dim,
      metric,
      cpuMs: Number(cpuMs.toFixed(3)),
      gpuTotalMs: Number(gpuTotalMs.toFixed(3)),
      gpuUploadMs: Number(gpuUploadMs.toFixed(3)),
      gpuComputeAndReadMs: Number(gpuComputeAndReadMs.toFixed(3)),
      speedup: Number((cpuMs / gpuTotalMs).toFixed(2)),
      maxAbsDiff: Number(maxAbsDiff.toExponential(2)),
      topIndex: gpuTopIdx,
      topDistance: Number(gpuTopDist.toFixed(6)),
    };
  } catch (err) {
    return {
      backendUsed: 'cpu-fallback',
      adapterName: 'CPU Float32 fallback',
      vectorCount: count,
      dimension: dim,
      metric,
      cpuMs: Number(cpuMs.toFixed(3)),
      gpuTotalMs: Number(cpuMs.toFixed(3)),
      gpuUploadMs: 0,
      gpuComputeAndReadMs: Number(cpuMs.toFixed(3)),
      speedup: 1,
      maxAbsDiff: 0,
      topIndex,
      topDistance: Number(topDistance.toFixed(6)),
      fallbackReason: err instanceof Error ? err.message : String(err),
    };
  } finally {
    device?.destroy();
  }
}
