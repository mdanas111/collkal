#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <collkal/collkal.hpp>
#include <collkal/ivf.hpp>
#include <collkal/quantization.hpp>

namespace collkal::bench {

struct BenchmarkResult {
    std::string name;
    double build_ms = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double qps = 0.0;
    double recall_at_k = 0.0;
};

inline std::vector<std::vector<float>> generate_clustered_vectors(
    std::size_t count,
    std::size_t dimension,
    std::size_t clusters = 8,
    double spread = 0.25,
    uint64_t seed = 42
) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> nd(0.0, 1.0);
    std::vector<std::vector<float>> centers(std::max<std::size_t>(1, clusters), std::vector<float>(dimension, 0.0f));
    for (auto& c : centers) {
        double norm_sq = 0.0;
        for (std::size_t d = 0; d < dimension; ++d) {
            const double val = nd(rng);
            c[d] = static_cast<float>(val);
            norm_sq += val * val;
        }
        const float inv = static_cast<float>(1.0 / std::max(1e-9, std::sqrt(norm_sq)));
        for (float& x : c) x *= inv;
    }

    std::vector<std::vector<float>> out;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto& base = centers[i % centers.size()];
        std::vector<float> v(dimension, 0.0f);
        double norm_sq = 0.0;
        for (std::size_t d = 0; d < dimension; ++d) {
            const double val = static_cast<double>(base[d]) + nd(rng) * spread;
            v[d] = static_cast<float>(val);
            norm_sq += val * val;
        }
        const float inv = static_cast<float>(1.0 / std::max(1e-9, std::sqrt(norm_sq)));
        for (float& x : v) x *= inv;
        out.push_back(std::move(v));
    }
    return out;
}

inline double percentile(std::vector<double> sorted_vals, double pct) {
    if (sorted_vals.empty()) return 0.0;
    const std::size_t idx = static_cast<std::size_t>(std::round((pct / 100.0) * static_cast<double>(sorted_vals.size() - 1)));
    return sorted_vals[std::min(idx, sorted_vals.size() - 1)];
}

inline BenchmarkResult profile(
    const std::string& name,
    const std::vector<std::vector<float>>& queries,
    const std::vector<std::set<std::string>>& ground_truth,
    const std::function<std::vector<std::string>(const std::vector<float>&)>& fn,
    std::size_t k,
    double build_ms
) {
    std::vector<double> lats;
    lats.reserve(queries.size());
    std::size_t hits = 0;
    const auto t_start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < queries.size(); ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        const auto ids = fn(queries[i]);
        const auto t1 = std::chrono::steady_clock::now();
        lats.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        const std::size_t lim = std::min(k, ids.size());
        for (std::size_t j = 0; j < lim; ++j) {
            if (ground_truth[i].count(ids[j])) hits += 1;
        }
    }
    const double total_s = std::max(1e-9, std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count());
    std::sort(lats.begin(), lats.end());
    const double denom = static_cast<double>(std::max<std::size_t>(1, queries.size() * k));
    return {
        name,
        build_ms,
        percentile(lats, 50.0),
        percentile(lats, 95.0),
        static_cast<double>(queries.size()) / total_s,
        static_cast<double>(hits) / denom
    };
}

inline std::vector<BenchmarkResult> run_suite(
    std::size_t num_vectors = 256,
    std::size_t dimension = 32,
    std::size_t num_queries = 32,
    std::size_t k = 10
) {
    const auto data = generate_clustered_vectors(num_vectors, dimension, 8, 0.25, 42);
    const auto queries = generate_clustered_vectors(num_queries, dimension, 8, 0.25, 142);
    std::vector<std::string> ids(num_vectors);
    for (std::size_t i = 0; i < num_vectors; ++i) ids[i] = "p-" + std::to_string(i);

    auto flat_fn = [&](const std::vector<float>& q) {
        std::vector<std::pair<float, std::string>> scored;
        scored.reserve(num_vectors);
        for (std::size_t i = 0; i < num_vectors; ++i) {
            scored.emplace_back(detail::compute_distance(q, data[i].data(), dimension, DistanceMetric::Cosine), ids[i]);
        }
        std::sort(scored.begin(), scored.end());
        std::vector<std::string> top;
        const std::size_t lim = std::min(k, scored.size());
        for (std::size_t i = 0; i < lim; ++i) top.push_back(scored[i].second);
        return top;
    };

    std::vector<std::set<std::string>> truth;
    truth.reserve(num_queries);
    for (const auto& q : queries) {
        const auto top = flat_fn(q);
        truth.emplace_back(top.begin(), top.end());
    }

    std::vector<BenchmarkResult> results;
    results.push_back(profile("Flat (Exact)", queries, truth, flat_fn, k, 0.0));

    auto t0 = std::chrono::steady_clock::now();
    detail::HNSWIndex hnsw(dimension, DistanceMetric::Cosine, {12, 100, 48});
    for (std::size_t i = 0; i < num_vectors; ++i) hnsw.upsert(ids[i], data[i]);
    double hnsw_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    results.push_back(profile("HNSW (M=12, ef=48)", queries, truth, [&](const std::vector<float>& q) {
        auto hits = hnsw.search(q, k, 48, false, [](const std::string&) { return true; });
        std::vector<std::string> out;
        for (const auto& [_, id] : hits) out.push_back(id);
        return out;
    }, k, hnsw_ms));

    const std::size_t nlist = recommend_nlist(num_vectors);
    t0 = std::chrono::steady_clock::now();
    IVFFlatIndex ivf(dimension, DistanceMetric::Cosine, nlist, std::max<std::size_t>(2, nlist / 4));
    ivf.train(data);
    for (std::size_t i = 0; i < num_vectors; ++i) ivf.upsert(ids[i], data[i]);
    double ivf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    results.push_back(profile("IVFFlat (nlist=" + std::to_string(nlist) + ")", queries, truth, [&](const std::vector<float>& q) {
        auto hits = ivf.search(q, k);
        std::vector<std::string> out;
        for (const auto& [id, _] : hits) out.push_back(id);
        return out;
    }, k, ivf_ms));

    return results;
}

}  // namespace collkal::bench
