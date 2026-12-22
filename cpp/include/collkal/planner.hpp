#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <sstream>
#include <string>
#include <vector>

namespace collkal::planner {

struct CollectionProfile {
    std::size_t num_vectors = 0;
    std::size_t dimension = 1;
    std::string metric = "cosine";
    bool has_hnsw = true;
    bool has_ivf = false;
    bool has_bm25 = false;
    double tombstone_ratio = 0.0;
};

struct QueryShape {
    std::size_t top_k = 10;
    bool has_text_query = false;
    bool has_filter = false;
    double estimated_selectivity = 1.0;
    double target_recall = 0.95;
    bool prefer_exact = false;
};

struct QueryPlan {
    std::string index_strategy;   // flat | kd_tree | hnsw | ivf | hybrid_rrf | rp_forest
    std::string filter_strategy;  // none | pre_filter | post_filter | iterative
    std::size_t ef_search = 0;
    std::size_t nprobe = 0;
    std::size_t estimated_distance_ops = 0;
    double estimated_latency_ms = 0.0;
    bool suggest_compaction = false;
    std::vector<std::string> reasons;
};

inline QueryPlan plan_query(const CollectionProfile& profile, const QueryShape& query) {
    QueryPlan plan;
    const std::size_t n = profile.num_vectors;
    const std::size_t d = std::max<std::size_t>(1, profile.dimension);
    const std::size_t k = std::max<std::size_t>(1, query.top_k);
    const double sel = std::clamp(query.estimated_selectivity, 0.0, 1.0);

    if (n == 0) {
        plan.index_strategy = "flat";
        plan.filter_strategy = "none";
        plan.reasons.emplace_back("Collection is empty.");
        return plan;
    }

    plan.suggest_compaction = profile.tombstone_ratio >= 0.25;
    if (plan.suggest_compaction) {
        plan.reasons.emplace_back("High tombstone ratio warrants segment compaction.");
    }

    if (!query.has_filter) {
        plan.filter_strategy = "none";
    } else if (sel <= 0.08) {
        plan.filter_strategy = "pre_filter";
        plan.reasons.emplace_back("Low filter selectivity favors exact pre-filtering.");
    } else if (sel >= 0.65) {
        plan.filter_strategy = "post_filter";
        plan.reasons.emplace_back("High filter selectivity favors post-filtering.");
    } else {
        plan.filter_strategy = "iterative";
        plan.reasons.emplace_back("Moderate filter selectivity favors iterative expansion.");
    }

    const std::size_t eff_n = (plan.filter_strategy == "pre_filter")
        ? static_cast<std::size_t>(static_cast<double>(n) * sel)
        : n;

    if (query.has_text_query && profile.has_bm25) {
        plan.index_strategy = "hybrid_rrf";
        plan.ef_search = std::max<std::size_t>(k * 4, 64);
        plan.estimated_distance_ops = std::min(eff_n, std::max<std::size_t>(k * 8, static_cast<std::size_t>(std::log2(static_cast<double>(std::max<std::size_t>(n, 2))) * 24.0)));
        plan.reasons.emplace_back("Text + vector query with BM25 selects hybrid RRF fusion.");
    } else if (query.prefer_exact || eff_n <= 2000 || plan.filter_strategy == "pre_filter") {
        plan.index_strategy = "flat";
        plan.estimated_distance_ops = eff_n;
        plan.reasons.emplace_back("Small candidate set or exact requirement favors flat scan.");
    } else if (d <= 16 && query.target_recall >= 0.99 && profile.metric == "l2") {
        plan.index_strategy = "kd_tree";
        plan.estimated_distance_ops = std::max<std::size_t>(k * 4, static_cast<std::size_t>(std::sqrt(static_cast<double>(n)) * 4.0));
        plan.reasons.emplace_back("Low-dimensional exact L2 query suits median-split KD-tree.");
    } else if (profile.has_hnsw && (n <= 250000 || query.target_recall >= 0.93)) {
        plan.index_strategy = "hnsw";
        const std::size_t base_ef = query.target_recall >= 0.98 ? 160 : (query.target_recall >= 0.94 ? 96 : 56);
        plan.ef_search = std::max<std::size_t>(k * 2, base_ef);
        plan.estimated_distance_ops = std::min(
            n,
            static_cast<std::size_t>(std::log2(static_cast<double>(std::max<std::size_t>(n, 2))) * static_cast<double>(plan.ef_search) * 0.65));
        plan.reasons.emplace_back("HNSW selected for balanced recall and sub-linear latency.");
    } else if (profile.has_ivf) {
        plan.index_strategy = "ivf";
        const std::size_t nlist = std::max<std::size_t>(4, static_cast<std::size_t>(std::sqrt(static_cast<double>(n))));
        const double ratio = query.target_recall >= 0.95 ? 0.20 : 0.08;
        plan.nprobe = std::clamp(static_cast<std::size_t>(std::ceil(static_cast<double>(nlist) * ratio)), std::size_t{2}, nlist);
        plan.estimated_distance_ops = (n / nlist) * plan.nprobe;
        plan.reasons.emplace_back("IVF selected for large-scale inverted-list throughput.");
    } else {
        plan.index_strategy = "rp_forest";
        plan.estimated_distance_ops = std::min(n, std::max<std::size_t>(k * 10, static_cast<std::size_t>(std::sqrt(static_cast<double>(n)) * 6.0)));
        plan.reasons.emplace_back("Random-projection forest selected as ANN fallback.");
    }

    const double overhead = (plan.index_strategy == "hnsw" || plan.index_strategy == "hybrid_rrf") ? 0.04 : 0.01;
    plan.estimated_latency_ms = static_cast<double>(plan.estimated_distance_ops * d) * 1.8e-6 + overhead;
    return plan;
}

inline std::string explain_plan(const QueryPlan& plan) {
    std::ostringstream oss;
    oss << "Index: " << plan.index_strategy << " | Filter: " << plan.filter_strategy << '\n';
    oss << "Params: ef_search=" << plan.ef_search << ", nprobe=" << plan.nprobe << '\n';
    oss << "Estimated ops: " << plan.estimated_distance_ops << " (~" << plan.estimated_latency_ms << " ms)";
    if (plan.suggest_compaction) {
        oss << "\nMaintenance: compaction recommended";
    }
    for (const auto& reason : plan.reasons) {
        oss << "\n  - " << reason;
    }
    return oss.str();
}

}  // namespace collkal::planner
