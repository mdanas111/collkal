#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace collkal::eval {

struct QueryJudgment {
    std::string query_id;
    std::unordered_set<std::string> relevant_ids;
    std::unordered_map<std::string, double> grades;
};

struct QueryMetrics {
    std::string query_id;
    std::size_t k = 0;
    double recall = 0.0;
    double precision = 0.0;
    double f1 = 0.0;
    double hit_rate = 0.0;
    double reciprocal_rank = 0.0;
    double average_precision = 0.0;
    double ndcg = 0.0;
    double latency_ms = 0.0;
};

struct EvaluationReport {
    std::string name;
    std::size_t k = 0;
    std::size_t num_queries = 0;
    double mean_recall = 0.0;
    double mean_precision = 0.0;
    double mean_f1 = 0.0;
    double mean_hit_rate = 0.0;
    double mrr = 0.0;
    double map_score = 0.0;
    double mean_ndcg = 0.0;
    double latency_p50_ms = 0.0;
    double latency_p95_ms = 0.0;
    double latency_p99_ms = 0.0;
    std::vector<QueryMetrics> per_query;
};

inline std::vector<std::string> dedupe_top_k(const std::vector<std::string>& retrieved, std::size_t k) {
    if (k == 0) {
        throw std::invalid_argument("k must be positive");
    }
    std::unordered_set<std::string> seen;
    std::vector<std::string> out;
    out.reserve(std::min(k, retrieved.size()));
    for (const auto& id : retrieved) {
        if (seen.insert(id).second) {
            out.push_back(id);
            if (out.size() == k) {
                break;
            }
        }
    }
    return out;
}

inline double recall_at_k(
    const std::vector<std::string>& retrieved,
    const std::unordered_set<std::string>& relevant,
    std::size_t k) {
    if (relevant.empty()) {
        return 0.0;
    }
    const auto top = dedupe_top_k(retrieved, k);
    std::size_t hits = 0;
    for (const auto& id : top) {
        if (relevant.count(id) > 0) {
            ++hits;
        }
    }
    return static_cast<double>(hits) / static_cast<double>(relevant.size());
}

inline double precision_at_k(
    const std::vector<std::string>& retrieved,
    const std::unordered_set<std::string>& relevant,
    std::size_t k) {
    const auto top = dedupe_top_k(retrieved, k);
    std::size_t hits = 0;
    for (const auto& id : top) {
        if (relevant.count(id) > 0) {
            ++hits;
        }
    }
    return static_cast<double>(hits) / static_cast<double>(k);
}

inline double f1_at_k(
    const std::vector<std::string>& retrieved,
    const std::unordered_set<std::string>& relevant,
    std::size_t k) {
    const double p = precision_at_k(retrieved, relevant, k);
    const double r = recall_at_k(retrieved, relevant, k);
    return (p + r) <= 0.0 ? 0.0 : (2.0 * p * r) / (p + r);
}

inline double hit_rate_at_k(
    const std::vector<std::string>& retrieved,
    const std::unordered_set<std::string>& relevant,
    std::size_t k) {
    const auto top = dedupe_top_k(retrieved, k);
    for (const auto& id : top) {
        if (relevant.count(id) > 0) {
            return 1.0;
        }
    }
    return 0.0;
}

inline double reciprocal_rank(
    const std::vector<std::string>& retrieved,
    const std::unordered_set<std::string>& relevant,
    std::size_t k) {
    const auto top = dedupe_top_k(retrieved, k);
    for (std::size_t i = 0; i < top.size(); ++i) {
        if (relevant.count(top[i]) > 0) {
            return 1.0 / static_cast<double>(i + 1);
        }
    }
    return 0.0;
}

inline double average_precision_at_k(
    const std::vector<std::string>& retrieved,
    const std::unordered_set<std::string>& relevant,
    std::size_t k) {
    if (relevant.empty()) {
        return 0.0;
    }
    const auto top = dedupe_top_k(retrieved, k);
    std::size_t hits = 0;
    double sum = 0.0;
    for (std::size_t i = 0; i < top.size(); ++i) {
        if (relevant.count(top[i]) > 0) {
            ++hits;
            sum += static_cast<double>(hits) / static_cast<double>(i + 1);
        }
    }
    const std::size_t denom = std::min(relevant.size(), k);
    return denom == 0 ? 0.0 : (sum / static_cast<double>(denom));
}

inline double ndcg_at_k(
    const std::vector<std::string>& retrieved,
    const QueryJudgment& judgment,
    std::size_t k) {
    const auto top = dedupe_top_k(retrieved, k);
    auto grade_of = [&](const std::string& id) -> double {
        if (!judgment.grades.empty()) {
            auto it = judgment.grades.find(id);
            return it == judgment.grades.end() ? 0.0 : it->second;
        }
        return judgment.relevant_ids.count(id) > 0 ? 1.0 : 0.0;
    };
    double dcg = 0.0;
    for (std::size_t i = 0; i < top.size(); ++i) {
        const double rel = grade_of(top[i]);
        if (rel > 0.0) {
            dcg += (std::pow(2.0, rel) - 1.0) / std::log2(static_cast<double>(i + 2));
        }
    }
    std::vector<double> ideal_rels;
    if (!judgment.grades.empty()) {
        for (const auto& [_, g] : judgment.grades) {
            if (g > 0.0) {
                ideal_rels.push_back(g);
            }
        }
    } else {
        ideal_rels.assign(judgment.relevant_ids.size(), 1.0);
    }
    std::sort(ideal_rels.begin(), ideal_rels.end(), std::greater<double>());
    double idcg = 0.0;
    const std::size_t limit = std::min(k, ideal_rels.size());
    for (std::size_t i = 0; i < limit; ++i) {
        idcg += (std::pow(2.0, ideal_rels[i]) - 1.0) / std::log2(static_cast<double>(i + 2));
    }
    return idcg <= 0.0 ? 0.0 : (dcg / idcg);
}

inline double percentile(std::vector<double> values, double p) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    if (p <= 0.0) return values.front();
    if (p >= 100.0) return values.back();
    const double idx = (p / 100.0) * static_cast<double>(values.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
    const std::size_t hi = static_cast<std::size_t>(std::ceil(idx));
    if (lo == hi) return values[lo];
    const double frac = idx - static_cast<double>(lo);
    return values[lo] * (1.0 - frac) + values[hi] * frac;
}

inline EvaluationReport evaluate_run(
    const std::string& name,
    const std::vector<QueryJudgment>& judgments,
    const std::unordered_map<std::string, std::vector<std::string>>& results,
    std::size_t k = 10,
    const std::unordered_map<std::string, double>* latencies_ms = nullptr) {
    EvaluationReport rep;
    rep.name = name;
    rep.k = k;
    rep.num_queries = judgments.size();
    if (judgments.empty()) {
        return rep;
    }
    std::vector<double> lats;
    lats.reserve(judgments.size());
    for (const auto& j : judgments) {
        const auto rit = results.find(j.query_id);
        const std::vector<std::string> empty;
        const auto& retrieved = rit == results.end() ? empty : rit->second;
        double lat = 0.0;
        if (latencies_ms) {
            const auto lit = latencies_ms->find(j.query_id);
            if (lit != latencies_ms->end()) {
                lat = lit->second;
            }
        }
        lats.push_back(lat);
        QueryMetrics qm;
        qm.query_id = j.query_id;
        qm.k = k;
        qm.recall = recall_at_k(retrieved, j.relevant_ids, k);
        qm.precision = precision_at_k(retrieved, j.relevant_ids, k);
        qm.f1 = f1_at_k(retrieved, j.relevant_ids, k);
        qm.hit_rate = hit_rate_at_k(retrieved, j.relevant_ids, k);
        qm.reciprocal_rank = reciprocal_rank(retrieved, j.relevant_ids, k);
        qm.average_precision = average_precision_at_k(retrieved, j.relevant_ids, k);
        qm.ndcg = ndcg_at_k(retrieved, j, k);
        qm.latency_ms = lat;
        rep.mean_recall += qm.recall;
        rep.mean_precision += qm.precision;
        rep.mean_f1 += qm.f1;
        rep.mean_hit_rate += qm.hit_rate;
        rep.mrr += qm.reciprocal_rank;
        rep.map_score += qm.average_precision;
        rep.mean_ndcg += qm.ndcg;
        rep.per_query.push_back(std::move(qm));
    }
    const double n = static_cast<double>(judgments.size());
    rep.mean_recall /= n;
    rep.mean_precision /= n;
    rep.mean_f1 /= n;
    rep.mean_hit_rate /= n;
    rep.mrr /= n;
    rep.map_score /= n;
    rep.mean_ndcg /= n;
    rep.latency_p50_ms = percentile(lats, 50.0);
    rep.latency_p95_ms = percentile(lats, 95.0);
    rep.latency_p99_ms = percentile(lats, 99.0);
    return rep;
}

inline std::string format_markdown_table(const std::vector<EvaluationReport>& reports) {
    std::ostringstream oss;
    oss << "| Run | K | Queries | Recall@K | Precision@K | MRR | MAP | nDCG@K | P50 ms | P95 ms |\n";
    oss << "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |";
    oss << std::fixed << std::setprecision(4);
    for (const auto& r : reports) {
        oss << "\n| " << r.name << " | " << r.k << " | " << r.num_queries
            << " | " << r.mean_recall << " | " << r.mean_precision
            << " | " << r.mrr << " | " << r.map_score << " | " << r.mean_ndcg
            << " | " << std::setprecision(2) << r.latency_p50_ms
            << " | " << r.latency_p95_ms << std::setprecision(4) << " |";
    }
    return oss.str();
}

}  // namespace collkal::eval
