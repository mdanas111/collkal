#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace collkal {

enum class ComputeBackend {
    Auto,
    CPU,
    CUDA,
    Metal
};

struct ComputeDeviceInfo {
    ComputeBackend active_backend = ComputeBackend::CPU;
    std::string device_name = "CPU Portable Float32";
    bool gpu_available = false;
    std::size_t device_memory_mb = 0;
};

inline std::string compute_backend_to_string(ComputeBackend b) {
    switch (b) {
        case ComputeBackend::Auto: return "auto";
        case ComputeBackend::CPU: return "cpu";
        case ComputeBackend::CUDA: return "cuda";
        case ComputeBackend::Metal: return "metal";
    }
    return "cpu";
}

#ifdef COLLKAL_ENABLE_CUDA
// Implemented in cpp/src/cuda_distance.cu when built with -DCOLLKAL_ENABLE_CUDA=ON.
extern "C" bool collkal_cuda_is_available(char* out_name, std::size_t out_name_len, std::size_t* out_mem_mb);
extern "C" int collkal_cuda_batch_distances(
    const float* query,
    const float* matrix,
    float* out_distances,
    std::size_t count,
    std::size_t dim,
    int metric_code
);
#endif

inline ComputeDeviceInfo detect_compute_backend(ComputeBackend preferred = ComputeBackend::Auto) {
    ComputeDeviceInfo info;
    if (preferred == ComputeBackend::CPU) {
        return info;
    }

#ifdef COLLKAL_ENABLE_CUDA
    if (preferred == ComputeBackend::Auto || preferred == ComputeBackend::CUDA) {
        char name_buf[256] = {};
        std::size_t mem_mb = 0;
        if (collkal_cuda_is_available(name_buf, sizeof(name_buf), &mem_mb)) {
            info.active_backend = ComputeBackend::CUDA;
            info.device_name = name_buf[0] ? std::string(name_buf) : "NVIDIA CUDA GPU";
            info.gpu_available = true;
            info.device_memory_mb = mem_mb;
            return info;
        }
    }
#endif

    return info;
}

inline bool gpu_batch_distances(
    const float* query,
    const float* matrix,
    float* out_distances,
    std::size_t count,
    std::size_t dim,
    int metric_code
) {
#ifdef COLLKAL_ENABLE_CUDA
    if (count > 0 && dim > 0) {
        return collkal_cuda_batch_distances(query, matrix, out_distances, count, dim, metric_code) == 0;
    }
#else
    (void)query;
    (void)matrix;
    (void)out_distances;
    (void)count;
    (void)dim;
    (void)metric_code;
#endif
    return false;
}

}  // namespace collkal
