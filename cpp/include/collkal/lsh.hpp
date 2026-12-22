#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace collkal::lsh {

struct LshHit {
    std::string id;
    double distance = 0.0;
};

struct LshStats {
    std::size_t num_tables = 0;
    std::size_t num_points = 0;
    double avg_buckets_per_table = 0.0;
    std::size_t max_bucket_size = 0;
};

inline double dot(const std::vector<float>& a, const std::vector<float>& b) noexcept {
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return sum;
}

inline double cosine_distance(const std::vector<float>& a, const std::vector<float>& b) noexcept {
    double dp = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double x = static_cast<double>(a[i]);
        const double y = static_cast<double>(b[i]);
        dp += x * y;
        na += x * x;
        nb += y * y;
    }
    if (na <= 1e-24 || nb <= 1e-24) return 1.0;
    return 1.0 - std::clamp(dp / (std::sqrt(na) * std::sqrt(nb)), -1.0, 1.0);
}

inline double euclidean_distance(const std::vector<float>& a, const std::vector<float>& b) noexcept {
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sum += d * d;
    }
    return std::sqrt(sum);
}

class CosineLSHIndex {
public:
    CosineLSHIndex(
        std::size_t dimension,
        std::size_t num_tables = 8,
        std::size_t hash_bits = 12,
        std::uint64_t seed = 42)
        : dimension_(dimension), num_tables_(num_tables), hash_bits_(hash_bits) {
        if (dimension == 0 || num_tables == 0 || hash_bits == 0 || hash_bits > 63) {
            throw std::invalid_argument("Invalid CosineLSHIndex parameters");
        }
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        planes_.resize(num_tables);
        tables_.resize(num_tables);
        for (std::size_t t = 0; t < num_tables; ++t) {
            planes_[t].resize(hash_bits, std::vector<float>(dimension, 0.0f));
            for (std::size_t b = 0; b < hash_bits; ++b) {
                for (std::size_t d = 0; d < dimension; ++d) {
                    planes_[t][b][d] = dist(rng);
                }
            }
        }
    }

    std::size_t size() const noexcept { return vectors_.size(); }

    void add(const std::string& id, std::vector<float> vector) {
        if (vector.size() != dimension_) {
            throw std::invalid_argument("Vector dimension mismatch");
        }
        if (vectors_.count(id) > 0) {
            erase(id);
        }
        std::vector<std::uint64_t> sigs(num_tables_, 0);
        for (std::size_t t = 0; t < num_tables_; ++t) {
            const std::uint64_t sig = signature(t, vector);
            sigs[t] = sig;
            tables_[t][sig].push_back(id);
        }
        signatures_[id] = std::move(sigs);
        vectors_[id] = std::move(vector);
    }

    bool erase(const std::string& id) {
        auto sit = signatures_.find(id);
        if (sit == signatures_.end()) {
            return false;
        }
        for (std::size_t t = 0; t < num_tables_; ++t) {
            auto bit = tables_[t].find(sit->second[t]);
            if (bit == tables_[t].end()) {
                continue;
            }
            auto& bucket = bit->second;
            bucket.erase(std::remove(bucket.begin(), bucket.end(), id), bucket.end());
            if (bucket.empty()) {
                tables_[t].erase(bit);
            }
        }
        signatures_.erase(sit);
        vectors_.erase(id);
        return true;
    }

    std::vector<LshHit> query(
        const std::vector<float>& q,
        std::size_t top_k = 10,
        std::size_t multi_probe_bits = 0) const {
        if (q.size() != dimension_) {
            throw std::invalid_argument("Query dimension mismatch");
        }
        if (top_k == 0 || vectors_.empty()) {
            return {};
        }
        std::unordered_set<std::string> candidates;
        for (std::size_t t = 0; t < num_tables_; ++t) {
            const std::uint64_t base = signature(t, q);
            if (auto it = tables_[t].find(base); it != tables_[t].end()) {
                candidates.insert(it->second.begin(), it->second.end());
            }
            if (multi_probe_bits > 0) {
                std::vector<std::pair<double, std::size_t>> margins;
                margins.reserve(hash_bits_);
                for (std::size_t b = 0; b < hash_bits_; ++b) {
                    margins.emplace_back(std::abs(dot(q, planes_[t][b])), b);
                }
                std::sort(margins.begin(), margins.end());
                const std::size_t flips = std::min(multi_probe_bits, hash_bits_);
                for (std::size_t i = 0; i < flips; ++i) {
                    const std::uint64_t probed = base ^ (1ull << margins[i].second);
                    if (auto it = tables_[t].find(probed); it != tables_[t].end()) {
                        candidates.insert(it->second.begin(), it->second.end());
                    }
                }
            }
        }
        std::vector<LshHit> hits;
        hits.reserve(candidates.size());
        for (const auto& id : candidates) {
            hits.push_back({id, cosine_distance(q, vectors_.at(id))});
        }
        std::sort(hits.begin(), hits.end(), [](const LshHit& a, const LshHit& b) {
            if (a.distance != b.distance) return a.distance < b.distance;
            return a.id < b.id;
        });
        if (hits.size() > top_k) {
            hits.resize(top_k);
        }
        return hits;
    }

    LshStats stats() const noexcept {
        std::size_t total_buckets = 0;
        std::size_t max_bucket = 0;
        for (const auto& table : tables_) {
            total_buckets += table.size();
            for (const auto& [_, bucket] : table) {
                max_bucket = std::max(max_bucket, bucket.size());
            }
        }
        return LshStats{
            num_tables_,
            vectors_.size(),
            num_tables_ ? static_cast<double>(total_buckets) / static_cast<double>(num_tables_) : 0.0,
            max_bucket,
        };
    }

private:
    std::uint64_t signature(std::size_t table_idx, const std::vector<float>& vec) const noexcept {
        std::uint64_t sig = 0;
        for (std::size_t b = 0; b < hash_bits_; ++b) {
            if (dot(vec, planes_[table_idx][b]) >= 0.0) {
                sig |= (1ull << b);
            }
        }
        return sig;
    }

    std::size_t dimension_;
    std::size_t num_tables_;
    std::size_t hash_bits_;
    std::vector<std::vector<std::vector<float>>> planes_;
    std::vector<std::unordered_map<std::uint64_t, std::vector<std::string>>> tables_;
    std::unordered_map<std::string, std::vector<float>> vectors_;
    std::unordered_map<std::string, std::vector<std::uint64_t>> signatures_;
};

class EuclideanLSHIndex {
public:
    EuclideanLSHIndex(
        std::size_t dimension,
        std::size_t num_tables = 8,
        std::size_t num_projections = 4,
        double bucket_width = 1.5,
        std::uint64_t seed = 99)
        : dimension_(dimension),
          num_tables_(num_tables),
          num_projections_(num_projections),
          bucket_width_(bucket_width) {
        if (dimension == 0 || num_tables == 0 || num_projections == 0 || bucket_width <= 0.0) {
            throw std::invalid_argument("Invalid EuclideanLSHIndex parameters");
        }
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> ndist(0.0f, 1.0f);
        std::uniform_real_distribution<double> udist(0.0, bucket_width);
        proj_.resize(num_tables);
        bias_.resize(num_tables);
        tables_.resize(num_tables);
        for (std::size_t t = 0; t < num_tables; ++t) {
            proj_[t].resize(num_projections, std::vector<float>(dimension, 0.0f));
            bias_[t].resize(num_projections, 0.0);
            for (std::size_t p = 0; p < num_projections; ++p) {
                bias_[t][p] = udist(rng);
                for (std::size_t d = 0; d < dimension; ++d) {
                    proj_[t][p][d] = ndist(rng);
                }
            }
        }
    }

    std::size_t size() const noexcept { return vectors_.size(); }

    void add(const std::string& id, std::vector<float> vector) {
        if (vector.size() != dimension_) {
            throw std::invalid_argument("Vector dimension mismatch");
        }
        if (vectors_.count(id) > 0) {
            erase(id);
        }
        std::vector<std::string> keys(num_tables_);
        for (std::size_t t = 0; t < num_tables_; ++t) {
            std::string k = hash_key(t, vector);
            keys[t] = k;
            tables_[t][k].push_back(id);
        }
        keys_[id] = std::move(keys);
        vectors_[id] = std::move(vector);
    }

    bool erase(const std::string& id) {
        auto kit = keys_.find(id);
        if (kit == keys_.end()) {
            return false;
        }
        for (std::size_t t = 0; t < num_tables_; ++t) {
            auto bit = tables_[t].find(kit->second[t]);
            if (bit == tables_[t].end()) continue;
            auto& bucket = bit->second;
            bucket.erase(std::remove(bucket.begin(), bucket.end(), id), bucket.end());
            if (bucket.empty()) tables_[t].erase(bit);
        }
        keys_.erase(kit);
        vectors_.erase(id);
        return true;
    }

    std::vector<LshHit> query(const std::vector<float>& q, std::size_t top_k = 10) const {
        if (q.size() != dimension_) {
            throw std::invalid_argument("Query dimension mismatch");
        }
        if (top_k == 0 || vectors_.empty()) {
            return {};
        }
        std::unordered_set<std::string> candidates;
        for (std::size_t t = 0; t < num_tables_; ++t) {
            const std::string k = hash_key(t, q);
            if (auto it = tables_[t].find(k); it != tables_[t].end()) {
                candidates.insert(it->second.begin(), it->second.end());
            }
        }
        std::vector<LshHit> hits;
        hits.reserve(candidates.size());
        for (const auto& id : candidates) {
            hits.push_back({id, euclidean_distance(q, vectors_.at(id))});
        }
        std::sort(hits.begin(), hits.end(), [](const LshHit& a, const LshHit& b) {
            if (a.distance != b.distance) return a.distance < b.distance;
            return a.id < b.id;
        });
        if (hits.size() > top_k) {
            hits.resize(top_k);
        }
        return hits;
    }

private:
    std::string hash_key(std::size_t table_idx, const std::vector<float>& vec) const {
        std::string key;
        for (std::size_t p = 0; p < num_projections_; ++p) {
            const double h = (dot(vec, proj_[table_idx][p]) + bias_[table_idx][p]) / bucket_width_;
            const long long bucket = static_cast<long long>(std::floor(h));
            if (p > 0) key.push_back(':');
            key += std::to_string(bucket);
        }
        return key;
    }

    std::size_t dimension_;
    std::size_t num_tables_;
    std::size_t num_projections_;
    double bucket_width_;
    std::vector<std::vector<std::vector<float>>> proj_;
    std::vector<std::vector<double>> bias_;
    std::vector<std::unordered_map<std::string, std::vector<std::string>>> tables_;
    std::unordered_map<std::string, std::vector<float>> vectors_;
    std::unordered_map<std::string, std::vector<std::string>> keys_;
};

}  // namespace collkal::lsh
