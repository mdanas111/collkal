#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "collkal/linalg.hpp"

namespace collkal::anomaly {

struct AnomalyScore {
    std::string id;
    double score = 0.0;
    bool is_anomaly = false;
};

inline double euclidean(const std::vector<float>& a, const std::vector<float>& b) noexcept {
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sum += d * d;
    }
    return std::sqrt(sum);
}

inline std::vector<float> compute_centroid(const std::vector<std::vector<float>>& vectors) {
    if (vectors.empty()) {
        return {};
    }
    const std::size_t dim = vectors.front().size();
    std::vector<double> acc(dim, 0.0);
    for (const auto& v : vectors) {
        if (v.size() != dim) {
            throw std::invalid_argument("All vectors must match dimension");
        }
        for (std::size_t d = 0; d < dim; ++d) {
            acc[d] += static_cast<double>(v[d]);
        }
    }
    const double inv = 1.0 / static_cast<double>(vectors.size());
    std::vector<float> out(dim, 0.0f);
    for (std::size_t d = 0; d < dim; ++d) {
        out[d] = static_cast<float>(acc[d] * inv);
    }
    return out;
}

inline std::vector<AnomalyScore> centroid_zscore_outliers(
    const std::vector<std::string>& ids,
    const std::vector<std::vector<float>>& vectors,
    double z_threshold = 2.5) {
    if (ids.size() != vectors.size()) {
        throw std::invalid_argument("ids and vectors length mismatch");
    }
    const std::size_t n = vectors.size();
    if (n < 2) {
        std::vector<AnomalyScore> out;
        for (const auto& id : ids) out.push_back({id, 0.0, false});
        return out;
    }
    const auto center = compute_centroid(vectors);
    std::vector<double> dists(n, 0.0);
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        dists[i] = euclidean(vectors[i], center);
        sum += dists[i];
    }
    const double mean = sum / static_cast<double>(n);
    double var = 0.0;
    for (double d : dists) {
        const double diff = d - mean;
        var += diff * diff;
    }
    const double stddev = std::sqrt(var / static_cast<double>(n));
    std::vector<AnomalyScore> results;
    results.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double z = stddev > 1e-12 ? ((dists[i] - mean) / stddev) : 0.0;
        results.push_back({ids[i], z, z >= z_threshold});
    }
    std::sort(results.begin(), results.end(), [](const AnomalyScore& a, const AnomalyScore& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.id < b.id;
    });
    return results;
}

inline std::vector<AnomalyScore> knn_distance_outliers(
    const std::vector<std::string>& ids,
    const std::vector<std::vector<float>>& vectors,
    std::size_t k = 5,
    double threshold_ratio = 1.8) {
    if (ids.size() != vectors.size()) {
        throw std::invalid_argument("ids and vectors length mismatch");
    }
    const std::size_t n = vectors.size();
    if (n <= 1) {
        std::vector<AnomalyScore> out;
        for (const auto& id : ids) out.push_back({id, 0.0, false});
        return out;
    }
    const std::size_t eff_k = std::max<std::size_t>(1, std::min(k, n - 1));
    std::vector<double> avg_dists(n, 0.0);
    double global_sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        std::vector<double> d;
        d.reserve(n - 1);
        for (std::size_t j = 0; j < n; ++j) {
            if (i != j) {
                d.push_back(euclidean(vectors[i], vectors[j]));
            }
        }
        std::sort(d.begin(), d.end());
        double s = 0.0;
        for (std::size_t idx = 0; idx < eff_k; ++idx) {
            s += d[idx];
        }
        avg_dists[i] = s / static_cast<double>(eff_k);
        global_sum += avg_dists[i];
    }
    const double global_mean = global_sum / static_cast<double>(n);
    std::vector<AnomalyScore> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double ratio = global_mean > 1e-12 ? (avg_dists[i] / global_mean) : 0.0;
        out.push_back({ids[i], ratio, ratio > threshold_ratio && global_mean > 1e-12});
    }
    std::sort(out.begin(), out.end(), [](const AnomalyScore& a, const AnomalyScore& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.id < b.id;
    });
    return out;
}

inline std::vector<AnomalyScore> local_outlier_factor(
    const std::vector<std::string>& ids,
    const std::vector<std::vector<float>>& vectors,
    std::size_t k = 5,
    double lof_threshold = 1.5) {
    if (ids.size() != vectors.size()) {
        throw std::invalid_argument("ids and vectors length mismatch");
    }
    const std::size_t n = vectors.size();
    if (n <= 2) {
        std::vector<AnomalyScore> out;
        for (const auto& id : ids) out.push_back({id, 1.0, false});
        return out;
    }
    const std::size_t eff_k = std::max<std::size_t>(1, std::min(k, n - 1));
    std::vector<std::vector<double>> dmat(n, std::vector<double>(n, 0.0));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i + 1; j < n; ++j) {
            const double d = euclidean(vectors[i], vectors[j]);
            dmat[i][j] = d;
            dmat[j][i] = d;
        }
    }

    std::vector<double> k_dist(n, 0.0);
    std::vector<std::vector<std::size_t>> nbrs(n);
    for (std::size_t i = 0; i < n; ++i) {
        std::vector<std::pair<double, std::size_t>> ordered;
        ordered.reserve(n - 1);
        for (std::size_t j = 0; j < n; ++j) {
            if (i != j) ordered.emplace_back(dmat[i][j], j);
        }
        std::sort(ordered.begin(), ordered.end());
        k_dist[i] = ordered[eff_k - 1].first;
        nbrs[i].reserve(eff_k);
        for (std::size_t idx = 0; idx < eff_k; ++idx) {
            nbrs[i].push_back(ordered[idx].second);
        }
    }

    std::vector<double> lrd(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        double reach = 0.0;
        for (std::size_t nb : nbrs[i]) {
            reach += std::max(k_dist[nb], dmat[i][nb]);
        }
        lrd[i] = 1.0 / std::max(reach / static_cast<double>(eff_k), 1e-12);
    }

    std::vector<AnomalyScore> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        double nb_lrd = 0.0;
        for (std::size_t nb : nbrs[i]) {
            nb_lrd += lrd[nb];
        }
        const double score = (nb_lrd / static_cast<double>(eff_k)) / std::max(lrd[i], 1e-12);
        out.push_back({ids[i], score, score >= lof_threshold});
    }
    std::sort(out.begin(), out.end(), [](const AnomalyScore& a, const AnomalyScore& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.id < b.id;
    });
    return out;
}

inline std::vector<AnomalyScore> mahalanobis_outliers(
    const std::vector<std::string>& ids,
    const std::vector<std::vector<float>>& vectors,
    double reg = 1e-3,
    double quantile = 0.95) {
    if (ids.size() != vectors.size()) {
        throw std::invalid_argument("ids and vectors length mismatch");
    }
    const std::size_t n = vectors.size();
    if (n < 3) {
        std::vector<AnomalyScore> out;
        for (const auto& id : ids) out.push_back({id, 0.0, false});
        return out;
    }
    const auto mat = linalg::Matrix::from_rows(vectors);
    const auto means = linalg::column_means(mat);
    const auto centered = linalg::center_columns(mat, means);
    auto cov = linalg::covariance_matrix(centered, true);
    for (std::size_t i = 0; i < cov.rows; ++i) {
        cov(i, i) += reg;
    }
    const auto chol = linalg::cholesky(cov);
    std::vector<double> dists(n, 0.0);
    for (std::size_t r = 0; r < n; ++r) {
        std::vector<double> y(mat.cols, 0.0);
        double sq = 0.0;
        for (std::size_t i = 0; i < mat.cols; ++i) {
            double s = centered(r, i);
            for (std::size_t k = 0; k < i; ++k) {
                s -= chol(i, k) * y[k];
            }
            y[i] = s / chol(i, i);
            sq += y[i] * y[i];
        }
        dists[r] = std::sqrt(sq);
    }
    auto sorted_d = dists;
    std::sort(sorted_d.begin(), sorted_d.end());
    const std::size_t q_idx = std::min(
        sorted_d.size() - 1,
        static_cast<std::size_t>(std::floor(quantile * static_cast<double>(sorted_d.size() - 1))));
    const double cutoff = sorted_d[q_idx];
    std::vector<AnomalyScore> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
        out.push_back({ids[i], dists[i], dists[i] > cutoff});
    }
    std::sort(out.begin(), out.end(), [](const AnomalyScore& a, const AnomalyScore& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.id < b.id;
    });
    return out;
}

}  // namespace collkal::anomaly
