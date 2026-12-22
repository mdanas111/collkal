#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace collkal::text {

struct BM25Hit {
    std::string id;
    double score = 0.0;
    std::vector<std::string> matched_terms;
};

struct FusionHit {
    std::string id;
    double rrf_score = 0.0;
    std::optional<std::size_t> vector_rank;
    std::optional<std::size_t> bm25_rank;
    std::optional<float> vector_distance;
    std::optional<double> bm25_score;
};

inline const std::unordered_set<std::string>& default_stop_words() {
    static const std::unordered_set<std::string> words = {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do",
        "does", "for", "from", "had", "has", "have", "how", "if", "in", "into",
        "is", "it", "its", "not", "of", "on", "or", "our", "that", "the",
        "their", "then", "this", "to", "use", "used", "using", "was", "were",
        "what", "when", "where", "which", "who", "why", "will", "with", "you"
    };
    return words;
}

inline std::vector<std::string> tokenize(const std::string& input, std::size_t min_length = 2) {
    const auto& stops = default_stop_words();
    std::vector<std::string> tokens;
    std::string current;
    auto flush = [&]() {
        if (current.size() >= min_length && !stops.count(current)) {
            tokens.push_back(current);
        }
        current.clear();
    };
    for (unsigned char ch : input) {
        if (std::isalnum(ch) || ch == '_') {
            current.push_back(static_cast<char>(std::tolower(ch)));
        } else {
            flush();
        }
    }
    flush();
    return tokens;
}

class BM25Index {
public:
    BM25Index(double k1 = 1.5, double b = 0.75, double delta = 0.5)
        : k1_(k1), b_(b), delta_(delta) {}

    void index_document(const std::string& id, const std::string& text) {
        remove_document(id);
        const auto tokens = tokenize(text);
        const double dl = static_cast<double>(tokens.size());
        doc_lengths_[id] = dl;
        total_length_ += dl;
        std::unordered_map<std::string, double> tf;
        for (const auto& t : tokens) tf[t] += 1.0;
        for (const auto& [term, freq] : tf) {
            postings_[term][id] = freq;
        }
    }

    void index_payload(const std::string& id, const std::map<std::string, std::string>& payload) {
        std::string combined;
        for (const auto& [k, v] : payload) {
            if (!combined.empty()) combined.push_back(' ');
            combined += v;
            if (k == "title" || k == "tags") {
                combined.push_back(' ');
                combined += v;
            }
        }
        index_document(id, combined);
    }

    bool remove_document(const std::string& id) {
        auto it = doc_lengths_.find(id);
        if (it == doc_lengths_.end()) return false;
        total_length_ = std::max(0.0, total_length_ - it->second);
        doc_lengths_.erase(it);
        for (auto pit = postings_.begin(); pit != postings_.end();) {
            pit->second.erase(id);
            if (pit->second.empty()) {
                pit = postings_.erase(pit);
            } else {
                ++pit;
            }
        }
        return true;
    }

    std::vector<BM25Hit> search(const std::string& query, std::size_t k = 10) const {
        if (k == 0 || doc_lengths_.empty()) return {};
        const auto raw_terms = tokenize(query);
        if (raw_terms.empty()) return {};
        std::set<std::string> unique_terms(raw_terms.begin(), raw_terms.end());

        const double n_docs = static_cast<double>(doc_lengths_.size());
        const double avg_dl = total_length_ > 0.0 ? (total_length_ / n_docs) : 1.0;

        std::unordered_map<std::string, double> scores;
        std::unordered_map<std::string, std::vector<std::string>> matched;

        for (const auto& term : unique_terms) {
            auto pit = postings_.find(term);
            if (pit == postings_.end()) continue;
            const double df = static_cast<double>(pit->second.size());
            const double idf = std::log(1.0 + (n_docs - df + 0.5) / (df + 0.5));
            for (const auto& [doc_id, tf] : pit->second) {
                const double dl = doc_lengths_.at(doc_id);
                const double norm = 1.0 - b_ + b_ * (dl / avg_dl);
                const double denom = tf + k1_ * norm;
                scores[doc_id] += idf * (((tf * (k1_ + 1.0)) / denom) + delta_);
                matched[doc_id].push_back(term);
            }
        }

        std::vector<BM25Hit> hits;
        hits.reserve(scores.size());
        for (const auto& [doc_id, sc] : scores) {
            hits.push_back({doc_id, sc, matched[doc_id]});
        }
        std::sort(hits.begin(), hits.end(), [](const BM25Hit& a, const BM25Hit& b) {
            if (a.score != b.score) return a.score > b.score;
            return a.id < b.id;
        });
        if (hits.size() > k) hits.resize(k);
        return hits;
    }

    std::size_t document_count() const { return doc_lengths_.size(); }
    std::size_t vocab_size() const { return postings_.size(); }

private:
    double k1_;
    double b_;
    double delta_;
    std::unordered_map<std::string, std::unordered_map<std::string, double>> postings_;
    std::unordered_map<std::string, double> doc_lengths_;
    double total_length_ = 0.0;
};

inline std::vector<FusionHit> reciprocal_rank_fusion(
    const std::vector<std::pair<std::string, float>>& vector_results,
    const std::vector<BM25Hit>& bm25_results,
    double vector_weight = 0.65,
    double bm25_weight = 0.35,
    double rrf_k = 60.0,
    std::size_t top_k = 10
) {
    std::unordered_map<std::string, FusionHit> by_id;
    for (std::size_t i = 0; i < vector_results.size(); ++i) {
        const auto& [id, dist] = vector_results[i];
        auto& h = by_id[id];
        h.id = id;
        h.vector_rank = i + 1;
        h.vector_distance = dist;
        h.rrf_score += vector_weight / (rrf_k + static_cast<double>(i + 1));
    }
    for (std::size_t i = 0; i < bm25_results.size(); ++i) {
        const auto& bh = bm25_results[i];
        auto& h = by_id[bh.id];
        h.id = bh.id;
        h.bm25_rank = i + 1;
        h.bm25_score = bh.score;
        h.rrf_score += bm25_weight / (rrf_k + static_cast<double>(i + 1));
    }
    std::vector<FusionHit> out;
    out.reserve(by_id.size());
    for (auto& [_, h] : by_id) out.push_back(std::move(h));
    std::sort(out.begin(), out.end(), [](const FusionHit& a, const FusionHit& b) {
        if (a.rrf_score != b.rrf_score) return a.rrf_score > b.rrf_score;
        const float da = a.vector_distance.value_or(std::numeric_limits<float>::max());
        const float db = b.vector_distance.value_or(std::numeric_limits<float>::max());
        if (da != db) return da < db;
        return a.id < b.id;
    });
    if (out.size() > top_k) out.resize(top_k);
    return out;
}

}  // namespace collkal::text
