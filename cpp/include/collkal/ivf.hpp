#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <collkal/collkal.hpp>
#include <collkal/quantization.hpp>

namespace collkal {

struct IVFStats {
    bool trained = false;
    std::size_t nlist = 0;
    std::size_t nprobe = 0;
    std::size_t total_vectors = 0;
    std::size_t non_empty_lists = 0;
    std::size_t min_list_size = 0;
    std::size_t max_list_size = 0;
    double avg_list_size = 0.0;
    double imbalance_factor = 0.0;
};

inline std::size_t recommend_nlist(std::size_t count) {
    if (count <= 64) return std::max<std::size_t>(1, std::min<std::size_t>(4, count));
    return std::max<std::size_t>(4, std::min<std::size_t>(4096, static_cast<std::size_t>(std::llround(std::sqrt(static_cast<double>(count))))));
}

class IVFFlatIndex {
public:
    IVFFlatIndex(std::size_t dimension, DistanceMetric metric = DistanceMetric::Cosine, std::size_t nlist = 16, std::size_t nprobe = 4)
        : dim_(dimension), metric_(metric), nlist_(std::max<std::size_t>(1, nlist)), nprobe_(std::max<std::size_t>(1, std::min(nprobe, std::max<std::size_t>(1, nlist)))) {
        if (dimension == 0) throw CollkalError("invalidArgument", "IVFFlat dimension must be >= 1");
    }

    void train(const std::vector<std::vector<float>>& vectors, std::size_t max_iters = 18, uint64_t seed = 42) {
        if (vectors.empty()) throw CollkalError("invalidArgument", "Cannot train IVFFlat on empty dataset");
        const std::size_t k = std::min(nlist_, vectors.size());
        centroids_ = quant::kmeans_pp(vectors, k, max_iters, seed);
        nlist_ = centroids_.size();
        nprobe_ = std::max<std::size_t>(1, std::min(nprobe_, nlist_));
        lists_.assign(nlist_, {});
        id_to_list_.clear();
        trained_ = true;
    }

    std::size_t upsert(const std::string& id, const std::vector<float>& vec) {
        if (!trained_) throw CollkalError("invalidState", "IVFFlatIndex must be trained before upsert");
        if (vec.size() != dim_) throw CollkalError("invalidDimension", "IVFFlat vector dimension mismatch");
        remove(id);
        const std::size_t cid = nearest_centroid(vec);
        lists_[cid].emplace_back(id, vec);
        id_to_list_[id] = cid;
        return cid;
    }

    bool remove(const std::string& id) {
        auto it = id_to_list_.find(id);
        if (it == id_to_list_.end()) return false;
        auto& bucket = lists_[it->second];
        bucket.erase(std::remove_if(bucket.begin(), bucket.end(), [&](const auto& entry) { return entry.first == id; }), bucket.end());
        id_to_list_.erase(it);
        return true;
    }

    std::vector<std::pair<std::string, float>> search(
        const std::vector<float>& query,
        std::size_t k,
        std::size_t nprobe_override = 0
    ) const {
        if (!trained_ || id_to_list_.empty() || k == 0) return {};
        const std::size_t probes = std::max<std::size_t>(1, std::min(nlist_, nprobe_override > 0 ? nprobe_override : nprobe_));

        std::vector<std::pair<float, std::size_t>> c_scores;
        c_scores.reserve(nlist_);
        for (std::size_t c = 0; c < nlist_; ++c) {
            c_scores.emplace_back(detail::compute_distance(query, centroids_[c].data(), dim_, metric_), c);
        }
        std::sort(c_scores.begin(), c_scores.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first < b.first;
            return a.second < b.second;
        });

        std::vector<std::pair<float, std::string>> candidates;
        for (std::size_t p = 0; p < probes; ++p) {
            const auto& bucket = lists_[c_scores[p].second];
            for (const auto& [id, vec] : bucket) {
                candidates.emplace_back(detail::compute_distance(query, vec.data(), dim_, metric_), id);
            }
        }
        std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first < b.first;
            return a.second < b.second;
        });
        if (candidates.size() > k) candidates.resize(k);

        std::vector<std::pair<std::string, float>> out;
        out.reserve(candidates.size());
        for (const auto& [dist, id] : candidates) out.emplace_back(id, dist);
        return out;
    }

    IVFStats stats() const {
        IVFStats s;
        s.trained = trained_;
        s.nlist = nlist_;
        s.nprobe = nprobe_;
        if (lists_.empty()) return s;
        s.min_list_size = std::numeric_limits<std::size_t>::max();
        double sum_sq = 0.0;
        for (const auto& b : lists_) {
            const std::size_t sz = b.size();
            s.total_vectors += sz;
            if (sz > 0) s.non_empty_lists += 1;
            s.min_list_size = std::min(s.min_list_size, sz);
            s.max_list_size = std::max(s.max_list_size, sz);
            sum_sq += static_cast<double>(sz) * static_cast<double>(sz);
        }
        s.avg_list_size = static_cast<double>(s.total_vectors) / static_cast<double>(lists_.size());
        if (s.total_vectors > 0) {
            s.imbalance_factor = (static_cast<double>(lists_.size()) * sum_sq) /
                (static_cast<double>(s.total_vectors) * static_cast<double>(s.total_vectors));
        }
        return s;
    }

    std::size_t size() const { return id_to_list_.size(); }

private:
    std::size_t dim_;
    DistanceMetric metric_;
    std::size_t nlist_;
    std::size_t nprobe_;
    std::vector<std::vector<float>> centroids_;
    std::vector<std::vector<std::pair<std::string, std::vector<float>>>> lists_;
    std::unordered_map<std::string, std::size_t> id_to_list_;
    bool trained_ = false;

    std::size_t nearest_centroid(const std::vector<float>& vec) const {
        std::size_t best_idx = 0;
        float best_dist = std::numeric_limits<float>::max();
        for (std::size_t i = 0; i < centroids_.size(); ++i) {
            const float d = detail::compute_distance(vec, centroids_[i].data(), dim_, metric_);
            if (d < best_dist) {
                best_dist = d;
                best_idx = i;
            }
        }
        return best_idx;
    }
};

}  // namespace collkal
