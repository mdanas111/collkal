#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace collkal::metrics {

enum class MetricKind {
    CosineDistance,
    CosineSimilarity,
    Euclidean,
    SquaredEuclidean,
    Manhattan,
    Chebyshev,
    Minkowski,
    DotProduct,
    NegativeDotProduct,
    Hamming,
    JaccardBinary,
    BrayCurtis,
    Canberra,
    CorrelationDistance,
    JensenShannon,
    Hellinger,
    SymmetricKl,
};

inline void ensure_same_dim(std::size_t a, std::size_t b) {
    if (a != b) {
        throw std::invalid_argument("Vector dimensions must match");
    }
}

inline double l2_norm(const std::vector<float>& v) noexcept {
    double sum = 0.0;
    for (float x : v) {
        const double dx = static_cast<double>(x);
        sum += dx * dx;
    }
    return std::sqrt(sum);
}

inline double l1_norm(const std::vector<float>& v) noexcept {
    double sum = 0.0;
    for (float x : v) {
        sum += std::abs(static_cast<double>(x));
    }
    return sum;
}

inline std::vector<float> normalize_l2(const std::vector<float>& v) {
    const double n = l2_norm(v);
    std::vector<float> out(v.size(), 0.0f);
    if (n <= 1e-12) {
        return out;
    }
    const double inv = 1.0 / n;
    for (std::size_t i = 0; i < v.size(); ++i) {
        out[i] = static_cast<float>(static_cast<double>(v[i]) * inv);
    }
    return out;
}

inline double dot_product(const std::vector<float>& a, const std::vector<float>& b) {
    ensure_same_dim(a.size(), b.size());
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return sum;
}

inline double negative_dot_product(const std::vector<float>& a, const std::vector<float>& b) {
    return -dot_product(a, b);
}

inline double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    ensure_same_dim(a.size(), b.size());
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double x = static_cast<double>(a[i]);
        const double y = static_cast<double>(b[i]);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if (na <= 1e-24 || nb <= 1e-24) {
        return 0.0;
    }
    const double sim = dot / (std::sqrt(na) * std::sqrt(nb));
    return std::clamp(sim, -1.0, 1.0);
}

inline double cosine_distance(const std::vector<float>& a, const std::vector<float>& b) {
    return 1.0 - cosine_similarity(a, b);
}

inline double squared_euclidean(const std::vector<float>& a, const std::vector<float>& b) {
    ensure_same_dim(a.size(), b.size());
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sum += d * d;
    }
    return sum;
}

inline double euclidean(const std::vector<float>& a, const std::vector<float>& b) {
    return std::sqrt(squared_euclidean(a, b));
}

inline double manhattan(const std::vector<float>& a, const std::vector<float>& b) {
    ensure_same_dim(a.size(), b.size());
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    }
    return sum;
}

inline double chebyshev(const std::vector<float>& a, const std::vector<float>& b) {
    ensure_same_dim(a.size(), b.size());
    double best = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > best) {
            best = d;
        }
    }
    return best;
}

inline double minkowski(const std::vector<float>& a, const std::vector<float>& b, double p) {
    ensure_same_dim(a.size(), b.size());
    if (p <= 0.0) {
        throw std::invalid_argument("Minkowski exponent p must be positive");
    }
    if (std::isinf(p)) {
        return chebyshev(a, b);
    }
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += std::pow(std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])), p);
    }
    return std::pow(sum, 1.0 / p);
}

inline double hamming(const std::vector<float>& a, const std::vector<float>& b) {
    ensure_same_dim(a.size(), b.size());
    std::size_t diff = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const bool ba = a[i] != 0.0f;
        const bool bb = b[i] != 0.0f;
        if (ba != bb) {
            ++diff;
        }
    }
    return static_cast<double>(diff);
}

inline double jaccard_binary(const std::vector<float>& a, const std::vector<float>& b) {
    ensure_same_dim(a.size(), b.size());
    std::size_t inter = 0;
    std::size_t uni = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const bool ba = a[i] != 0.0f;
        const bool bb = b[i] != 0.0f;
        if (ba || bb) {
            ++uni;
            if (ba && bb) {
                ++inter;
            }
        }
    }
    if (uni == 0) {
        return 0.0;
    }
    return 1.0 - static_cast<double>(inter) / static_cast<double>(uni);
}

inline double bray_curtis(const std::vector<float>& a, const std::vector<float>& b) {
    ensure_same_dim(a.size(), b.size());
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double x = static_cast<double>(a[i]);
        const double y = static_cast<double>(b[i]);
        num += std::abs(x - y);
        den += std::abs(x + y);
    }
    return den <= 1e-12 ? 0.0 : (num / den);
}

inline double canberra(const std::vector<float>& a, const std::vector<float>& b) {
    ensure_same_dim(a.size(), b.size());
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double x = static_cast<double>(a[i]);
        const double y = static_cast<double>(b[i]);
        const double den = std::abs(x) + std::abs(y);
        if (den > 1e-12) {
            sum += std::abs(x - y) / den;
        }
    }
    return sum;
}

inline double correlation_distance(const std::vector<float>& a, const std::vector<float>& b) {
    ensure_same_dim(a.size(), b.size());
    if (a.empty()) {
        return 0.0;
    }
    double mean_a = 0.0;
    double mean_b = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        mean_a += static_cast<double>(a[i]);
        mean_b += static_cast<double>(b[i]);
    }
    mean_a /= static_cast<double>(a.size());
    mean_b /= static_cast<double>(b.size());

    double num = 0.0;
    double da = 0.0;
    double db = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double x = static_cast<double>(a[i]) - mean_a;
        const double y = static_cast<double>(b[i]) - mean_b;
        num += x * y;
        da += x * x;
        db += y * y;
    }
    if (da <= 1e-24 || db <= 1e-24) {
        return 1.0;
    }
    const double r = std::clamp(num / (std::sqrt(da) * std::sqrt(db)), -1.0, 1.0);
    return 1.0 - r;
}

inline std::vector<double> to_probability_simplex(const std::vector<float>& v, double eps = 1e-12) {
    std::vector<double> out(v.size(), 0.0);
    double total = 0.0;
    for (std::size_t i = 0; i < v.size(); ++i) {
        const double clamped = std::max(0.0, static_cast<double>(v[i])) + eps;
        out[i] = clamped;
        total += clamped;
    }
    if (total <= 0.0) {
        return out;
    }
    const double inv = 1.0 / total;
    for (double& x : out) {
        x *= inv;
    }
    return out;
}

inline double jensen_shannon(const std::vector<float>& a, const std::vector<float>& b) {
    ensure_same_dim(a.size(), b.size());
    if (a.empty()) {
        return 0.0;
    }
    const auto p = to_probability_simplex(a);
    const auto q = to_probability_simplex(b);
    double kl_pm = 0.0;
    double kl_qm = 0.0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        const double m = 0.5 * (p[i] + q[i]);
        kl_pm += p[i] * std::log(p[i] / m);
        kl_qm += q[i] * std::log(q[i] / m);
    }
    return std::sqrt(std::max(0.0, 0.5 * (kl_pm + kl_qm)));
}

inline double hellinger(const std::vector<float>& a, const std::vector<float>& b) {
    ensure_same_dim(a.size(), b.size());
    if (a.empty()) {
        return 0.0;
    }
    const auto p = to_probability_simplex(a);
    const auto q = to_probability_simplex(b);
    double sum = 0.0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        const double d = std::sqrt(p[i]) - std::sqrt(q[i]);
        sum += d * d;
    }
    return std::sqrt(sum) / std::sqrt(2.0);
}

inline double symmetric_kl(const std::vector<float>& a, const std::vector<float>& b) {
    ensure_same_dim(a.size(), b.size());
    if (a.empty()) {
        return 0.0;
    }
    const auto p = to_probability_simplex(a);
    const auto q = to_probability_simplex(b);
    double sum = 0.0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        sum += (p[i] - q[i]) * std::log(p[i] / q[i]);
    }
    return 0.5 * sum;
}

inline double compute_metric(
    MetricKind kind,
    const std::vector<float>& a,
    const std::vector<float>& b,
    double minkowski_p = 3.0) {
    switch (kind) {
        case MetricKind::CosineDistance: return cosine_distance(a, b);
        case MetricKind::CosineSimilarity: return cosine_similarity(a, b);
        case MetricKind::Euclidean: return euclidean(a, b);
        case MetricKind::SquaredEuclidean: return squared_euclidean(a, b);
        case MetricKind::Manhattan: return manhattan(a, b);
        case MetricKind::Chebyshev: return chebyshev(a, b);
        case MetricKind::Minkowski: return minkowski(a, b, minkowski_p);
        case MetricKind::DotProduct: return dot_product(a, b);
        case MetricKind::NegativeDotProduct: return negative_dot_product(a, b);
        case MetricKind::Hamming: return hamming(a, b);
        case MetricKind::JaccardBinary: return jaccard_binary(a, b);
        case MetricKind::BrayCurtis: return bray_curtis(a, b);
        case MetricKind::Canberra: return canberra(a, b);
        case MetricKind::CorrelationDistance: return correlation_distance(a, b);
        case MetricKind::JensenShannon: return jensen_shannon(a, b);
        case MetricKind::Hellinger: return hellinger(a, b);
        case MetricKind::SymmetricKl: return symmetric_kl(a, b);
    }
    throw std::invalid_argument("Unknown metric kind");
}

inline MetricKind parse_metric(std::string_view name) {
    if (name == "cosine" || name == "cosine_distance") return MetricKind::CosineDistance;
    if (name == "cosine_similarity") return MetricKind::CosineSimilarity;
    if (name == "l2" || name == "euclidean") return MetricKind::Euclidean;
    if (name == "sq_l2" || name == "squared_euclidean") return MetricKind::SquaredEuclidean;
    if (name == "l1" || name == "manhattan") return MetricKind::Manhattan;
    if (name == "chebyshev" || name == "linf") return MetricKind::Chebyshev;
    if (name == "minkowski") return MetricKind::Minkowski;
    if (name == "dot" || name == "inner_product") return MetricKind::DotProduct;
    if (name == "neg_dot") return MetricKind::NegativeDotProduct;
    if (name == "hamming") return MetricKind::Hamming;
    if (name == "jaccard") return MetricKind::JaccardBinary;
    if (name == "bray_curtis") return MetricKind::BrayCurtis;
    if (name == "canberra") return MetricKind::Canberra;
    if (name == "correlation") return MetricKind::CorrelationDistance;
    if (name == "jensen_shannon" || name == "jsd") return MetricKind::JensenShannon;
    if (name == "hellinger") return MetricKind::Hellinger;
    if (name == "symmetric_kl" || name == "skl") return MetricKind::SymmetricKl;
    throw std::invalid_argument("Unknown metric name");
}

inline std::vector<std::vector<double>> pairwise_distance_matrix(
    const std::vector<std::vector<float>>& vectors,
    MetricKind kind = MetricKind::Euclidean,
    double minkowski_p = 3.0) {
    const std::size_t n = vectors.size();
    std::vector<std::vector<double>> matrix(n, std::vector<double>(n, 0.0));
    const bool symmetric = (kind != MetricKind::CosineSimilarity && kind != MetricKind::DotProduct);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t start = symmetric ? (i + 1) : 0;
        for (std::size_t j = start; j < n; ++j) {
            const double val = compute_metric(kind, vectors[i], vectors[j], minkowski_p);
            matrix[i][j] = val;
            if (symmetric) {
                matrix[j][i] = val;
            }
        }
    }
    return matrix;
}

struct MetricSummary {
    double min_value = 0.0;
    double max_value = 0.0;
    double mean_value = 0.0;
    double stddev_value = 0.0;
};

inline MetricSummary summarize_pairwise(
    const std::vector<std::vector<float>>& vectors,
    MetricKind kind = MetricKind::Euclidean) {
    const std::size_t n = vectors.size();
    if (n < 2) {
        return {};
    }
    std::vector<double> vals;
    vals.reserve((n * (n - 1)) / 2);
    double sum = 0.0;
    double min_v = std::numeric_limits<double>::infinity();
    double max_v = -std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            const double d = compute_metric(kind, vectors[i], vectors[j]);
            vals.push_back(d);
            sum += d;
            min_v = std::min(min_v, d);
            max_v = std::max(max_v, d);
        }
    }
    const double mean = sum / static_cast<double>(vals.size());
    double var = 0.0;
    for (double v : vals) {
        const double diff = v - mean;
        var += diff * diff;
    }
    var /= static_cast<double>(vals.size());
    return {min_v, max_v, mean, std::sqrt(var)};
}

}  // namespace collkal::metrics
