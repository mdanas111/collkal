#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace collkal::clustering_eval {

struct ClusteringReport {
    std::size_t num_points = 0;
    std::size_t num_clusters = 0;
    double inertia = 0.0;
    double silhouette = 0.0;
    double davies_bouldin = 0.0;
    double calinski_harabasz = 0.0;
};

inline double squared_l2(const std::vector<float>& a, const std::vector<float>& b) noexcept {
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sum += d * d;
    }
    return sum;
}

inline double l2(const std::vector<float>& a, const std::vector<float>& b) noexcept {
    return std::sqrt(squared_l2(a, b));
}

inline double squared_l2_d(const std::vector<float>& a, const std::vector<double>& b) noexcept {
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - b[i];
        sum += d * d;
    }
    return sum;
}

inline double l2_dd(const std::vector<double>& a, const std::vector<double>& b) noexcept {
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = a[i] - b[i];
        sum += d * d;
    }
    return std::sqrt(sum);
}

inline std::vector<double> compute_centroid(
    const std::vector<std::vector<float>>& vectors,
    const std::vector<std::size_t>& indices) {
    const std::size_t dim = vectors.front().size();
    std::vector<double> out(dim, 0.0);
    for (std::size_t idx : indices) {
        for (std::size_t d = 0; d < dim; ++d) {
            out[d] += static_cast<double>(vectors[idx][d]);
        }
    }
    const double inv = 1.0 / static_cast<double>(indices.size());
    for (double& v : out) {
        v *= inv;
    }
    return out;
}

inline double inertia_score(
    const std::vector<std::vector<float>>& vectors,
    const std::vector<int>& labels) {
    if (vectors.size() != labels.size()) {
        throw std::invalid_argument("vectors and labels length mismatch");
    }
    std::unordered_map<int, std::vector<std::size_t>> groups;
    for (std::size_t i = 0; i < vectors.size(); ++i) {
        groups[labels[i]].push_back(i);
    }
    double total = 0.0;
    for (const auto& [_, members] : groups) {
        const auto center = compute_centroid(vectors, members);
        for (std::size_t idx : members) {
            total += squared_l2_d(vectors[idx], center);
        }
    }
    return total;
}

inline double silhouette_score(
    const std::vector<std::vector<float>>& vectors,
    const std::vector<int>& labels) {
    if (vectors.size() != labels.size()) {
        throw std::invalid_argument("vectors and labels length mismatch");
    }
    const std::size_t n = vectors.size();
    std::unordered_map<int, std::vector<std::size_t>> groups;
    for (std::size_t i = 0; i < n; ++i) {
        groups[labels[i]].push_back(i);
    }
    if (n < 3 || groups.size() < 2 || groups.size() >= n) {
        return 0.0;
    }
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const auto& own = groups[labels[i]];
        if (own.size() <= 1) {
            continue;
        }
        double a_i = 0.0;
        for (std::size_t j : own) {
            if (j != i) {
                a_i += l2(vectors[i], vectors[j]);
            }
        }
        a_i /= static_cast<double>(own.size() - 1);

        double b_i = std::numeric_limits<double>::infinity();
        for (const auto& [lbl, members] : groups) {
            if (lbl == labels[i]) {
                continue;
            }
            double avg = 0.0;
            for (std::size_t j : members) {
                avg += l2(vectors[i], vectors[j]);
            }
            avg /= static_cast<double>(members.size());
            b_i = std::min(b_i, avg);
        }
        const double denom = std::max(a_i, b_i);
        if (denom > 1e-12) {
            sum += (b_i - a_i) / denom;
        }
    }
    return sum / static_cast<double>(n);
}

inline double davies_bouldin_score(
    const std::vector<std::vector<float>>& vectors,
    const std::vector<int>& labels) {
    if (vectors.size() != labels.size()) {
        throw std::invalid_argument("vectors and labels length mismatch");
    }
    std::map<int, std::vector<std::size_t>> groups;
    for (std::size_t i = 0; i < vectors.size(); ++i) {
        groups[labels[i]].push_back(i);
    }
    if (groups.size() < 2) {
        return 0.0;
    }
    std::vector<int> ids;
    std::vector<std::vector<double>> centroids;
    std::vector<double> scatter;
    for (const auto& [cid, members] : groups) {
        ids.push_back(cid);
        const auto c = compute_centroid(vectors, members);
        double s = 0.0;
        for (std::size_t idx : members) {
            s += std::sqrt(squared_l2_d(vectors[idx], c));
        }
        centroids.push_back(c);
        scatter.push_back(s / static_cast<double>(members.size()));
    }
    double total = 0.0;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        double worst = 0.0;
        for (std::size_t j = 0; j < ids.size(); ++j) {
            if (i == j) continue;
            const double dist = l2_dd(centroids[i], centroids[j]);
            if (dist <= 1e-12) continue;
            worst = std::max(worst, (scatter[i] + scatter[j]) / dist);
        }
        total += worst;
    }
    return total / static_cast<double>(ids.size());
}

inline double calinski_harabasz_score(
    const std::vector<std::vector<float>>& vectors,
    const std::vector<int>& labels) {
    if (vectors.size() != labels.size()) {
        throw std::invalid_argument("vectors and labels length mismatch");
    }
    const std::size_t n = vectors.size();
    std::unordered_map<int, std::vector<std::size_t>> groups;
    std::vector<std::size_t> all(n);
    for (std::size_t i = 0; i < n; ++i) {
        groups[labels[i]].push_back(i);
        all[i] = i;
    }
    const std::size_t k = groups.size();
    if (k < 2 || n <= k) {
        return 0.0;
    }
    const auto global_center = compute_centroid(vectors, all);
    double between = 0.0;
    double within = 0.0;
    for (const auto& [_, members] : groups) {
        const auto c = compute_centroid(vectors, members);
        const double d = l2_dd(c, global_center);
        between += static_cast<double>(members.size()) * (d * d);
        for (std::size_t idx : members) {
            within += squared_l2_d(vectors[idx], c);
        }
    }
    if (within <= 1e-12) {
        return 0.0;
    }
    return (between / static_cast<double>(k - 1)) / (within / static_cast<double>(n - k));
}

inline double adjusted_rand_index(
    const std::vector<int>& labels_true,
    const std::vector<int>& labels_pred) {
    if (labels_true.size() != labels_pred.size()) {
        throw std::invalid_argument("Label vectors must have equal length");
    }
    const std::size_t n = labels_true.size();
    if (n < 2) {
        return 1.0;
    }
    auto comb2 = [](std::size_t x) -> double {
        return x < 2 ? 0.0 : static_cast<double>(x * (x - 1)) * 0.5;
    };
    std::map<std::pair<int, int>, std::size_t> contingency;
    std::unordered_map<int, std::size_t> row_sums;
    std::unordered_map<int, std::size_t> col_sums;
    for (std::size_t i = 0; i < n; ++i) {
        ++contingency[{labels_true[i], labels_pred[i]}];
        ++row_sums[labels_true[i]];
        ++col_sums[labels_pred[i]];
    }
    double sum_c = 0.0, sum_a = 0.0, sum_b = 0.0;
    for (const auto& [_, v] : contingency) sum_c += comb2(v);
    for (const auto& [_, v] : row_sums) sum_a += comb2(v);
    for (const auto& [_, v] : col_sums) sum_b += comb2(v);
    const double total_pairs = comb2(n);
    const double expected = (sum_a * sum_b) / total_pairs;
    const double max_idx = 0.5 * (sum_a + sum_b);
    const double denom = max_idx - expected;
    if (std::abs(denom) <= 1e-12) {
        return sum_c == max_idx ? 1.0 : 0.0;
    }
    return (sum_c - expected) / denom;
}

inline ClusteringReport evaluate_clustering(
    const std::vector<std::vector<float>>& vectors,
    const std::vector<int>& labels) {
    std::unordered_map<int, int> seen;
    for (int l : labels) {
        seen[l] = 1;
    }
    return ClusteringReport{
        vectors.size(),
        seen.size(),
        inertia_score(vectors, labels),
        silhouette_score(vectors, labels),
        davies_bouldin_score(vectors, labels),
        calinski_harabasz_score(vectors, labels),
    };
}

}  // namespace collkal::clustering_eval
