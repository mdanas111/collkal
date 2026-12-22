#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <collkal/collkal.hpp>

namespace collkal::simd {

// 4-way loop-unrolled dot product for auto-vectorization under -O3
inline float dot_product(const float* a, const float* b, std::size_t dim) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    std::size_t i = 0;
    for (; i + 3 < dim; i += 4) {
        s0 += a[i + 0] * b[i + 0];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float total = (s0 + s1) + (s2 + s3);
    for (; i < dim; ++i) total += a[i] * b[i];
    return total;
}

inline float l2_squared(const float* a, const float* b, std::size_t dim) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    std::size_t i = 0;
    for (; i + 3 < dim; i += 4) {
        const float d0 = a[i + 0] - b[i + 0];
        const float d1 = a[i + 1] - b[i + 1];
        const float d2 = a[i + 2] - b[i + 2];
        const float d3 = a[i + 3] - b[i + 3];
        s0 += d0 * d0;
        s1 += d1 * d1;
        s2 += d2 * d2;
        s3 += d3 * d3;
    }
    float total = (s0 + s1) + (s2 + s3);
    for (; i < dim; ++i) {
        const float d = a[i] - b[i];
        total += d * d;
    }
    return total;
}

inline float cosine_distance(const float* a, const float* b, std::size_t dim) {
    float dot = 0.0f, na = 0.0f, nb = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    const float denom = std::sqrt(na) * std::sqrt(nb);
    return denom > 0.0f ? (1.0f - dot / denom) : 1.0f;
}

inline float distance(const float* a, const float* b, std::size_t dim, DistanceMetric metric) {
    switch (metric) {
        case DistanceMetric::L2: return std::sqrt(l2_squared(a, b, dim));
        case DistanceMetric::L2Squared: return l2_squared(a, b, dim);
        case DistanceMetric::InnerProduct: return -dot_product(a, b, dim);
        case DistanceMetric::Cosine: return cosine_distance(a, b, dim);
    }
    return cosine_distance(a, b, dim);
}

inline void batch_distances(
    const float* query,
    const float* matrix,
    float* out,
    std::size_t count,
    std::size_t dim,
    DistanceMetric metric
) {
    for (std::size_t row = 0; row < count; ++row) {
        out[row] = distance(query, matrix + row * dim, dim, metric);
    }
}

inline std::vector<float> add_weighted(
    const std::vector<float>& a,
    const std::vector<float>& b,
    float wa,
    float wb
) {
    const std::size_t n = a.size();
    std::vector<float> out(n, 0.0f);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = a[i] * wa + b[i] * wb;
    }
    return out;
}

inline float vector_norm(const std::vector<float>& v) {
    return std::sqrt(dot_product(v.data(), v.data(), v.size()));
}

}  // namespace collkal::simd
