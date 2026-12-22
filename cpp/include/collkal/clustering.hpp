#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <collkal/collkal.hpp>
#include <collkal/quantization.hpp>

namespace collkal::cluster {

struct ClusterSummary {
    std::size_t cluster_id = 0;
    std::size_t size = 0;
    std::vector<float> centroid;
    std::vector<std::string> member_ids;
    double mean_intra_distance = 0.0;
    std::string exemplar_id;
};

struct DuplicatePair {
    std::string id_a;
    std::string id_b;
    float distance = 0.0f;
};

inline std::vector<ClusterSummary> cluster_points(
    const std::vector<std::pair<std::string, std::vector<float>>>& points,
    std::size_t k = 4,
    DistanceMetric metric = DistanceMetric::Cosine,
    std::size_t max_iters = 20,
    uint64_t seed = 42
) {
    if (points.empty() || k == 0) return {};
    std::vector<std::vector<float>> vecs;
    vecs.reserve(points.size());
    for (const auto& [_, v] : points) vecs.push_back(v);

    const std::size_t actual_k = std::min(k, vecs.size());
    const auto centroids = quant::kmeans_pp(vecs, actual_k, max_iters, seed);
    const std::size_t dim = vecs.front().size();

    std::vector<std::vector<std::size_t>> groups(actual_k);
    for (std::size_t i = 0; i < points.size(); ++i) {
        std::size_t best_c = 0;
        float best_d = std::numeric_limits<float>::max();
        for (std::size_t c = 0; c < actual_k; ++c) {
            const float d = detail::compute_distance(points[i].second, centroids[c].data(), dim, metric);
            if (d < best_d) {
                best_d = d;
                best_c = c;
            }
        }
        groups[best_c].push_back(i);
    }

    std::vector<ClusterSummary> summaries;
    for (std::size_t c = 0; c < actual_k; ++c) {
        if (groups[c].empty()) continue;
        ClusterSummary s;
        s.cluster_id = c;
        s.size = groups[c].size();
        s.centroid = centroids[c];
        double sum_d = 0.0;
        float best_ex_d = std::numeric_limits<float>::max();
        for (std::size_t idx : groups[c]) {
            s.member_ids.push_back(points[idx].first);
            const float d = detail::compute_distance(points[idx].second, centroids[c].data(), dim, metric);
            sum_d += static_cast<double>(d);
            if (d < best_ex_d) {
                best_ex_d = d;
                s.exemplar_id = points[idx].first;
            }
        }
        s.mean_intra_distance = sum_d / static_cast<double>(groups[c].size());
        summaries.push_back(std::move(s));
    }

    std::sort(summaries.begin(), summaries.end(), [](const ClusterSummary& a, const ClusterSummary& b) {
        return a.size > b.size;
    });
    return summaries;
}

inline std::vector<DuplicatePair> find_near_duplicates(
    const std::vector<std::pair<std::string, std::vector<float>>>& points,
    DistanceMetric metric = DistanceMetric::Cosine,
    float max_distance = 0.08f,
    std::size_t max_pairs = 50
) {
    std::vector<DuplicatePair> pairs;
    if (points.size() < 2) return pairs;
    const std::size_t dim = points.front().second.size();
    for (std::size_t i = 0; i < points.size(); ++i) {
        for (std::size_t j = i + 1; j < points.size(); ++j) {
            const float d = detail::compute_distance(points[i].second, points[j].second.data(), dim, metric);
            if (d <= max_distance) {
                pairs.push_back({points[i].first, points[j].first, d});
            }
        }
    }
    std::sort(pairs.begin(), pairs.end(), [](const DuplicatePair& a, const DuplicatePair& b) {
        if (a.distance != b.distance) return a.distance < b.distance;
        return a.id_a < b.id_a;
    });
    if (pairs.size() > max_pairs) pairs.resize(max_pairs);
    return pairs;
}

inline std::vector<std::pair<std::string, float>> find_outliers(
    const std::vector<std::pair<std::string, std::vector<float>>>& points,
    DistanceMetric metric = DistanceMetric::Cosine,
    std::size_t top_k = 5
) {
    if (points.empty() || top_k == 0) return {};
    const std::size_t dim = points.front().second.size();
    std::vector<float> centroid(dim, 0.0f);
    for (const auto& [_, vec] : points) {
        for (std::size_t d = 0; d < dim; ++d) centroid[d] += vec[d];
    }
    const float inv = 1.0f / static_cast<float>(points.size());
    for (float& x : centroid) x *= inv;

    std::vector<std::pair<std::string, float>> scored;
    scored.reserve(points.size());
    for (const auto& [id, vec] : points) {
        scored.emplace_back(id, detail::compute_distance(vec, centroid.data(), dim, metric));
    }
    std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
        if (a.second != b.second) return a.second > b.second;
        return a.first < b.first;
    });
    if (scored.size() > top_k) scored.resize(top_k);
    return scored;
}

}  // namespace collkal::cluster
