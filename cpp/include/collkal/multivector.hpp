#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace collkal::multivector {

inline std::vector<float> normalize_token(const std::vector<float>& vec) {
    double sum = 0.0;
    for (float x : vec) {
        const double d = static_cast<double>(x);
        sum += d * d;
    }
    std::vector<float> out(vec.size(), 0.0f);
    const double n = std::sqrt(sum);
    if (n <= 1e-12) {
        return out;
    }
    const double inv = 1.0 / n;
    for (std::size_t i = 0; i < vec.size(); ++i) {
        out[i] = static_cast<float>(static_cast<double>(vec[i]) * inv);
    }
    return out;
}

inline double dot(const std::vector<float>& a, const std::vector<float>& b) noexcept {
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return sum;
}

struct MultiVector {
    std::vector<std::vector<float>> tokens;

    std::size_t num_tokens() const noexcept { return tokens.size(); }
    std::size_t dimension() const noexcept { return tokens.empty() ? 0 : tokens.front().size(); }

    static MultiVector from_raw(const std::vector<std::vector<float>>& raw, bool normalize = true) {
        MultiVector mv;
        mv.tokens.reserve(raw.size());
        std::size_t dim = 0;
        for (const auto& t : raw) {
            if (mv.tokens.empty()) {
                dim = t.size();
            } else if (t.size() != dim) {
                throw std::invalid_argument("All token vectors in MultiVector must match dimension");
            }
            mv.tokens.push_back(normalize ? normalize_token(t) : t);
        }
        return mv;
    }

    std::vector<float> mean_pool() const {
        if (tokens.empty()) {
            return {};
        }
        const std::size_t dim = dimension();
        std::vector<double> acc(dim, 0.0);
        for (const auto& tok : tokens) {
            for (std::size_t d = 0; d < dim; ++d) {
                acc[d] += static_cast<double>(tok[d]);
            }
        }
        const double inv = 1.0 / static_cast<double>(tokens.size());
        std::vector<float> out(dim, 0.0f);
        for (std::size_t d = 0; d < dim; ++d) {
            out[d] = static_cast<float>(acc[d] * inv);
        }
        return out;
    }

    std::vector<float> max_pool() const {
        if (tokens.empty()) {
            return {};
        }
        std::vector<float> out = tokens.front();
        for (std::size_t i = 1; i < tokens.size(); ++i) {
            for (std::size_t d = 0; d < out.size(); ++d) {
                out[d] = std::max(out[d], tokens[i][d]);
            }
        }
        return out;
    }
};

inline double maxsim(const MultiVector& query, const MultiVector& doc, bool average = false) {
    if (query.num_tokens() == 0 || doc.num_tokens() == 0) {
        return 0.0;
    }
    if (query.dimension() != doc.dimension()) {
        throw std::invalid_argument("MultiVector dimension mismatch in maxsim");
    }
    double total = 0.0;
    for (const auto& q_tok : query.tokens) {
        double best = -std::numeric_limits<double>::infinity();
        for (const auto& d_tok : doc.tokens) {
            best = std::max(best, dot(q_tok, d_tok));
        }
        total += best;
    }
    return average ? (total / static_cast<double>(query.num_tokens())) : total;
}

struct TokenAlignment {
    std::size_t query_idx = 0;
    std::size_t doc_idx = 0;
    double similarity = 0.0;
};

inline std::vector<TokenAlignment> align_tokens(const MultiVector& query, const MultiVector& doc) {
    if (query.num_tokens() == 0 || doc.num_tokens() == 0) {
        return {};
    }
    if (query.dimension() != doc.dimension()) {
        throw std::invalid_argument("MultiVector dimension mismatch in align_tokens");
    }
    std::vector<TokenAlignment> out;
    out.reserve(query.num_tokens());
    for (std::size_t qi = 0; qi < query.num_tokens(); ++qi) {
        std::size_t best_di = 0;
        double best_sim = -std::numeric_limits<double>::infinity();
        for (std::size_t di = 0; di < doc.num_tokens(); ++di) {
            const double sim = dot(query.tokens[qi], doc.tokens[di]);
            if (sim > best_sim) {
                best_sim = sim;
                best_di = di;
            }
        }
        out.push_back({qi, best_di, best_sim});
    }
    return out;
}

struct SearchHit {
    std::string id;
    double score = 0.0;
};

class MultiVectorIndex {
public:
    explicit MultiVectorIndex(std::size_t dimension) : dimension_(dimension) {
        if (dimension == 0) {
            throw std::invalid_argument("MultiVectorIndex dimension must be positive");
        }
    }

    std::size_t size() const noexcept { return docs_.size(); }
    std::size_t dimension() const noexcept { return dimension_; }

    void upsert(const std::string& id, MultiVector mv) {
        if (mv.num_tokens() > 0 && mv.dimension() != dimension_) {
            throw std::invalid_argument("MultiVector dimension mismatch on upsert");
        }
        auto centroid = mv.num_tokens() > 0 ? normalize_token(mv.mean_pool())
                                            : std::vector<float>(dimension_, 0.0f);
        centroids_[id] = std::move(centroid);
        docs_[id] = std::move(mv);
    }

    bool erase(const std::string& id) {
        centroids_.erase(id);
        return docs_.erase(id) > 0;
    }

    std::vector<SearchHit> search(
        const MultiVector& query,
        std::size_t top_k = 10,
        std::size_t shortlist_k = 0,
        bool average = false) const {
        if (top_k == 0 || docs_.empty() || query.num_tokens() == 0) {
            return {};
        }
        std::vector<std::string> candidates;
        if (shortlist_k > 0 && shortlist_k < docs_.size()) {
            const auto q_cent = normalize_token(query.mean_pool());
            std::vector<SearchHit> coarse;
            coarse.reserve(centroids_.size());
            for (const auto& [id, cent] : centroids_) {
                coarse.push_back({id, dot(q_cent, cent)});
            }
            std::sort(coarse.begin(), coarse.end(), [](const SearchHit& a, const SearchHit& b) {
                return a.score > b.score;
            });
            const std::size_t take = std::min(std::max(top_k, shortlist_k), coarse.size());
            candidates.reserve(take);
            for (std::size_t i = 0; i < take; ++i) {
                candidates.push_back(coarse[i].id);
            }
        } else {
            candidates.reserve(docs_.size());
            for (const auto& [id, _] : docs_) {
                candidates.push_back(id);
            }
        }

        std::vector<SearchHit> scored;
        scored.reserve(candidates.size());
        for (const auto& id : candidates) {
            scored.push_back({id, maxsim(query, docs_.at(id), average)});
        }
        std::sort(scored.begin(), scored.end(), [](const SearchHit& a, const SearchHit& b) {
            if (a.score != b.score) return a.score > b.score;
            return a.id < b.id;
        });
        if (scored.size() > top_k) {
            scored.resize(top_k);
        }
        return scored;
    }

private:
    std::size_t dimension_;
    std::unordered_map<std::string, MultiVector> docs_;
    std::unordered_map<std::string, std::vector<float>> centroids_;
};

}  // namespace collkal::multivector
