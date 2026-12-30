#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace collkal::sparse {

struct SparseVector {
    std::vector<std::uint32_t> indices;
    std::vector<float> values;

    SparseVector() = default;

    SparseVector(std::vector<std::uint32_t> idx, std::vector<float> vals)
        : indices(std::move(idx)), values(std::move(vals)) {
        if (indices.size() != values.size()) {
            throw std::invalid_argument("SparseVector indices and values must have equal length");
        }
        for (std::size_t i = 1; i < indices.size(); ++i) {
            if (indices[i] <= indices[i - 1]) {
                throw std::invalid_argument("SparseVector indices must be strictly ascending");
            }
        }
    }

    std::size_t nnz() const noexcept { return indices.size(); }

    double norm() const noexcept {
        double sum = 0.0;
        for (float v : values) {
            const double dv = static_cast<double>(v);
            sum += dv * dv;
        }
        return std::sqrt(sum);
    }

    static SparseVector from_dense(const std::vector<float>& dense, float min_abs = 1e-8f) {
        std::vector<std::uint32_t> idx;
        std::vector<float> vals;
        for (std::size_t i = 0; i < dense.size(); ++i) {
            if (std::abs(dense[i]) > min_abs) {
                idx.push_back(static_cast<std::uint32_t>(i));
                vals.push_back(dense[i]);
            }
        }
        return SparseVector(std::move(idx), std::move(vals));
    }

    std::vector<float> to_dense(std::size_t dim) const {
        std::vector<float> out(dim, 0.0f);
        for (std::size_t i = 0; i < indices.size(); ++i) {
            if (indices[i] < dim) {
                out[indices[i]] = values[i];
            }
        }
        return out;
    }

    SparseVector prune_top_k(std::size_t k) const {
        if (k == 0) {
            return {};
        }
        if (indices.size() <= k) {
            return *this;
        } 
        std::vector<std::pair<std::uint32_t, float>> items;
        items.reserve(indices.size()); 
        for (std::size_t i = 0; i < indices.size(); ++i) {
            items.emplace_back(indices[i], values[i]);
        }
        std::partial_sort(
            items.begin(),
            items.begin() + static_cast<std::ptrdiff_t>(k),
            items.end(),
            [](const auto& a, const auto& b) {
                return std::abs(a.second) > std::abs(b.second);
            });
        items.resize(k);
        std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });
        std::vector<std::uint32_t> out_idx;
        std::vector<float> out_val;
        out_idx.reserve(k);
        out_val.reserve(k);
        for (const auto& [id, val] : items) {
            out_idx.push_back(id);
            out_val.push_back(val);
        }
        return SparseVector(std::move(out_idx), std::move(out_val));
    }
};

inline double sparse_dot(const SparseVector& a, const SparseVector& b) noexcept {
    std::size_t i = 0;
    std::size_t j = 0;
    double sum = 0.0;
    while (i < a.indices.size() && j < b.indices.size()) {
        if (a.indices[i] == b.indices[j]) {
            sum += static_cast<double>(a.values[i]) * static_cast<double>(b.values[j]);
            ++i;
            ++j;
        } else if (a.indices[i] < b.indices[j]) {
            ++i;
        } else {
            ++j;
        }
    }
    return sum;
}

inline double sparse_cosine(const SparseVector& a, const SparseVector& b) noexcept {
    const double na = a.norm();
    const double nb = b.norm();
    if (na <= 1e-12 || nb <= 1e-12) {
        return 0.0;
    }
    return sparse_dot(a, b) / (na * nb);
}

inline SparseVector sparse_add(const SparseVector& a, const SparseVector& b) {
    std::map<std::uint32_t, float> merged;
    for (std::size_t i = 0; i < a.indices.size(); ++i) {
        merged[a.indices[i]] += a.values[i];
    }
    for (std::size_t i = 0; i < b.indices.size(); ++i) {
        merged[b.indices[i]] += b.values[i];
    }
    std::vector<std::uint32_t> idx;
    std::vector<float> vals;
    for (const auto& [k, v] : merged) {
        if (std::abs(v) > 1e-12f) {
            idx.push_back(k);
            vals.push_back(v);
        }
    }
    return SparseVector(std::move(idx), std::move(vals));
}

struct CSRMatrix {
    std::vector<std::size_t> indptr;
    std::vector<std::uint32_t> indices;
    std::vector<float> values;
    std::size_t num_cols = 0;

    std::size_t num_rows() const noexcept {
        return indptr.empty() ? 0 : (indptr.size() - 1);
    }

    static CSRMatrix from_vectors(const std::vector<SparseVector>& rows) {
        CSRMatrix m;
        m.indptr.push_back(0);
        std::uint32_t max_col = 0;
        bool any = false;
        for (const auto& v : rows) {
            m.indices.insert(m.indices.end(), v.indices.begin(), v.indices.end());
            m.values.insert(m.values.end(), v.values.begin(), v.values.end());
            m.indptr.push_back(m.indices.size());
            if (!v.indices.empty()) {
                any = true;
                max_col = std::max(max_col, v.indices.back());
            }
        }
        m.num_cols = any ? (static_cast<std::size_t>(max_col) + 1) : 0;
        return m;
    }

    SparseVector row(std::size_t r) const {
        if (r >= num_rows()) {
            throw std::out_of_range("CSRMatrix row out of bounds");
        }
        const std::size_t start = indptr[r];
        const std::size_t end = indptr[r + 1];
        return SparseVector(
            std::vector<std::uint32_t>(indices.begin() + static_cast<std::ptrdiff_t>(start),
                                       indices.begin() + static_cast<std::ptrdiff_t>(end)),
            std::vector<float>(values.begin() + static_cast<std::ptrdiff_t>(start),
                               values.begin() + static_cast<std::ptrdiff_t>(end)));
    }

    std::vector<double> matvec(const SparseVector& query) const {
        std::vector<double> scores(num_rows(), 0.0);
        for (std::size_t r = 0; r < num_rows(); ++r) {
            scores[r] = sparse_dot(row(r), query);
        }
        return scores;
    }
};

struct ScoredHit {
    std::string id;
    double score = 0.0;
};

class SparseInvertedIndex {
public:
    std::size_t size() const noexcept { return vectors_.size(); }
    std::size_t vocab_size() const noexcept { return postings_.size(); }

    void upsert(const std::string& doc_id, SparseVector vec) {
        if (vectors_.count(doc_id) > 0) {
            erase(doc_id);
        }
        for (std::size_t i = 0; i < vec.indices.size(); ++i) {
            postings_[vec.indices[i]].emplace_back(doc_id, vec.values[i]);
        }
        vectors_.emplace(doc_id, std::move(vec));
    }

    bool erase(const std::string& doc_id) {
        auto it = vectors_.find(doc_id);
        if (it == vectors_.end()) {
            return false;
        }
        for (std::uint32_t term : it->second.indices) {
            auto pit = postings_.find(term);
            if (pit == postings_.end()) {
                continue;
            }
            auto& list = pit->second;
            list.erase(
                std::remove_if(list.begin(), list.end(), [&](const auto& p) { return p.first == doc_id; }),
                list.end());
            if (list.empty()) {
                postings_.erase(pit);
            }
        }
        vectors_.erase(it);
        return true;
    }

    std::vector<ScoredHit> search(const SparseVector& query, std::size_t top_k = 10) const {
        if (top_k == 0 || query.nnz() == 0) {
            return {};
        }
        std::unordered_map<std::string, double> scores;
        for (std::size_t i = 0; i < query.indices.size(); ++i) {
            auto pit = postings_.find(query.indices[i]);
            if (pit == postings_.end()) {
                continue;
            }
            const double qw = static_cast<double>(query.values[i]);
            for (const auto& [doc_id, dw] : pit->second) {
                scores[doc_id] += qw * static_cast<double>(dw);
            }
        }
        std::vector<ScoredHit> ranked;
        ranked.reserve(scores.size());
        for (auto& [id, s] : scores) {
            ranked.push_back({id, s});
        }
        std::sort(ranked.begin(), ranked.end(), [](const ScoredHit& a, const ScoredHit& b) {
            if (a.score != b.score) return a.score > b.score;
            return a.id < b.id;
        });
        if (ranked.size() > top_k) {
            ranked.resize(top_k);
        }
        return ranked;
    }

private:
    std::unordered_map<std::uint32_t, std::vector<std::pair<std::string, float>>> postings_;
    std::unordered_map<std::string, SparseVector> vectors_;
};

inline std::vector<ScoredHit> fuse_sparse_and_dense(
    const std::vector<ScoredHit>& sparse_hits,
    const std::vector<ScoredHit>& dense_hits,
    double alpha = 0.5,
    std::size_t top_k = 10) {
    if (top_k == 0) {
        return {};
    }
    auto normalize_map = [](const std::vector<ScoredHit>& hits) {
        std::unordered_map<std::string, double> out;
        if (hits.empty()) {
            return out;
        }
        double lo = hits.front().score;
        double hi = hits.front().score;
        for (const auto& h : hits) {
            lo = std::min(lo, h.score);
            hi = std::max(hi, h.score);
        }
        const double span = hi - lo;
        for (const auto& h : hits) {
            out[h.id] = span <= 1e-12 ? 1.0 : ((h.score - lo) / span);
        }
        return out;
    };
    const auto sm = normalize_map(sparse_hits);
    const auto dm = normalize_map(dense_hits);
    std::unordered_map<std::string, double> fused;
    for (const auto& [id, val] : sm) {
        fused[id] += (1.0 - alpha) * val;
    }
    for (const auto& [id, val] : dm) {
        fused[id] += alpha * val;
    }
    std::vector<ScoredHit> out;
    out.reserve(fused.size());
    for (const auto& [id, s] : fused) {
        out.push_back({id, s});
    }
    std::sort(out.begin(), out.end(), [](const ScoredHit& a, const ScoredHit& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.id < b.id;
    });
    if (out.size() > top_k) {
        out.resize(top_k);
    }
    return out;
}

}  // namespace collkal::sparse
