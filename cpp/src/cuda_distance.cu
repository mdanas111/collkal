#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>

namespace {

__global__ void batch_distance_kernel(
    const float* __restrict__ query,
    const float* __restrict__ matrix,
    float* __restrict__ out_distances,
    std::size_t count,
    std::size_t dim,
    int metric_code
) {
    const std::size_t row = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= count) return;

    const float* vec = matrix + row * dim;

    // 0: L2, 1: L2Squared
    if (metric_code == 0 || metric_code == 1) {
        float sum = 0.0f;
        for (std::size_t d = 0; d < dim; ++d) {
            const float diff = query[d] - vec[d];
            sum += diff * diff;
        }
        out_distances[row] = (metric_code == 0) ? sqrtf(sum) : sum;
        return;
    }

    // 2: InnerProduct (negated so smaller = closer)
    if (metric_code == 2) {
        float dot = 0.0f;
        for (std::size_t d = 0; d < dim; ++d) {
            dot += query[d] * vec[d];
        }
        out_distances[row] = -dot;
        return;
    }

    // 3: Cosine distance (1 - cosine similarity)
    float dot = 0.0f;
    float na = 0.0f;
    float nb = 0.0f;
    for (std::size_t d = 0; d < dim; ++d) {
        const float a = query[d];
        const float b = vec[d];
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    const float denom = sqrtf(na) * sqrtf(nb);
    out_distances[row] = (denom == 0.0f) ? 1.0f : (1.0f - (dot / denom));
}

}  // namespace

extern "C" bool collkal_cuda_is_available(char* out_name, std::size_t out_name_len, std::size_t* out_mem_mb) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
        return false;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        return false;
    }
    if (out_name && out_name_len > 0) {
        std::snprintf(out_name, out_name_len, "%s (SM %d.%d)", prop.name, prop.major, prop.minor);
    }
    if (out_mem_mb) {
        *out_mem_mb = static_cast<std::size_t>(prop.totalGlobalMem / (1024ULL * 1024ULL));
    }
    return true;
}

extern "C" int collkal_cuda_batch_distances(
    const float* query,
    const float* matrix,
    float* out_distances,
    std::size_t count,
    std::size_t dim,
    int metric_code
) {
    const std::size_t query_bytes = dim * sizeof(float);
    const std::size_t matrix_bytes = count * dim * sizeof(float);
    const std::size_t out_bytes = count * sizeof(float);

    float* d_query = nullptr;
    float* d_matrix = nullptr;
    float* d_out = nullptr;

    cudaError_t err = cudaMalloc(&d_query, query_bytes);
    if (err != cudaSuccess) return -1;
    err = cudaMalloc(&d_matrix, matrix_bytes);
    if (err != cudaSuccess) {
        cudaFree(d_query);
        return -1;
    }
    err = cudaMalloc(&d_out, out_bytes);
    if (err != cudaSuccess) {
        cudaFree(d_query);
        cudaFree(d_matrix);
        return -1;
    }

    int status = 0;
    if (cudaMemcpy(d_query, query, query_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_matrix, matrix, matrix_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        status = -1;
    } else {
        constexpr int kThreads = 256;
        const int blocks = static_cast<int>((count + kThreads - 1) / kThreads);
        batch_distance_kernel<<<blocks, kThreads>>>(d_query, d_matrix, d_out, count, dim, metric_code);
        if (cudaGetLastError() != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess ||
            cudaMemcpy(out_distances, d_out, out_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            status = -1;
        }
    }

    cudaFree(d_query);
    cudaFree(d_matrix);
    cudaFree(d_out);
    return status;
}
