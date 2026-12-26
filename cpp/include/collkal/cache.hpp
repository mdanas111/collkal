#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace collkal::cache {

struct CacheStats {
    std::uint64_t hits = 0;
    std::uint64_t misses = 0;
    std::uint64_t evictions = 0;
    std::uint64_t expirations = 0;
    std::size_t size = 0;
    std::size_t capacity = 0;

    double hit_rate() const noexcept {
        const std::uint64_t total = hits + misses;
        return total == 0 ? 0.0 : static_cast<double>(hits) / static_cast<double>(total);
    }
};

template <typename V>
class LRUTTLCache {
public:
    using Clock = std::chrono::steady_clock;

    explicit LRUTTLCache(
        std::size_t capacity = 1024,
        std::chrono::milliseconds ttl = std::chrono::milliseconds(0))
        : capacity_(capacity), default_ttl_(ttl) {
        if (capacity == 0) {
            throw std::invalid_argument("LRUTTLCache capacity must be positive");
        }
    }

    std::optional<V> get(const std::string& key) {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = index_.find(key);
        if (it == index_.end()) {
            ++misses_;
            return std::nullopt;
        }
        const auto now = Clock::now();
        if (it->second->has_expiry && now >= it->second->expires_at) {
            order_.erase(it->second);
            index_.erase(it);
            ++expirations_;
            ++misses_;
            return std::nullopt;
        }
        order_.splice(order_.begin(), order_, it->second);
        ++hits_;
        return it->second->value;
    }

    void put(const std::string& key, V value, std::chrono::milliseconds ttl_override = std::chrono::milliseconds(-1)) {
        const auto effective_ttl = ttl_override.count() >= 0 ? ttl_override : default_ttl_;
        const bool has_exp = effective_ttl.count() > 0;
        const auto exp_at = has_exp ? (Clock::now() + effective_ttl) : Clock::time_point{}; 

        std::lock_guard<std::mutex> lock(mu_);
        auto it = index_.find(key);
        if (it != index_.end()) {
            it->second->value = std::move(value);
            it->second->has_expiry = has_exp;
            it->second->expires_at = exp_at;
            order_.splice(order_.begin(), order_, it->second);
            return;
        }
        while (order_.size() >= capacity_) {
            const auto& back = order_.back();
            index_.erase(back.key);
            order_.pop_back();
            ++evictions_;
        }
        order_.push_front(Entry{key, std::move(value), has_exp, exp_at});
        index_[key] = order_.begin();
    }

    bool invalidate(const std::string& key) {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = index_.find(key);
        if (it == index_.end()) {
            return false;
        }
        order_.erase(it->second);
        index_.erase(it);
        return true;
    }

    std::size_t invalidate_prefix(const std::string& prefix) {
        std::lock_guard<std::mutex> lock(mu_);
        std::size_t removed = 0;
        for (auto it = order_.begin(); it != order_.end();) {
            if (it->key.rfind(prefix, 0) == 0) {
                index_.erase(it->key);
                it = order_.erase(it);
                ++removed;
            } else {
                ++it;
            }
        }
        return removed;
    }

    std::size_t prune_expired() {
        const auto now = Clock::now();
        std::lock_guard<std::mutex> lock(mu_);
        std::size_t removed = 0;
        for (auto it = order_.begin(); it != order_.end();) {
            if (it->has_expiry && now >= it->expires_at) {
                index_.erase(it->key);
                it = order_.erase(it);
                ++removed;
                ++expirations_;
            } else {
                ++it;
            }
        }
        return removed;
    }

    void clear() {
        std::lock_guard<std::mutex> lock(mu_);
        order_.clear();
        index_.clear();
    }

    CacheStats stats() const {
        std::lock_guard<std::mutex> lock(mu_);
        return CacheStats{hits_, misses_, evictions_, expirations_, order_.size(), capacity_};
    }

private:
    struct Entry {
        std::string key;
        V value;
        bool has_expiry = false;
        Clock::time_point expires_at{};
    };

    std::size_t capacity_;
    std::chrono::milliseconds default_ttl_;
    mutable std::mutex mu_;
    std::list<Entry> order_;
    std::unordered_map<std::string, typename std::list<Entry>::iterator> index_;
    std::uint64_t hits_ = 0;
    std::uint64_t misses_ = 0;
    std::uint64_t evictions_ = 0;
    std::uint64_t expirations_ = 0;
};

template <typename V>
class SemanticQueryCache {
public:
    explicit SemanticQueryCache(std::size_t capacity = 256, double similarity_threshold = 0.96)
        : capacity_(capacity), threshold_(similarity_threshold) {
        if (capacity == 0) {
            throw std::invalid_argument("SemanticQueryCache capacity must be positive");
        }
        if (similarity_threshold < -1.0 || similarity_threshold > 1.0) {
            throw std::invalid_argument("similarity_threshold must be in [-1, 1]");
        }
    }

    struct LookupResult {
        std::optional<V> value;
        double similarity = 0.0;
    };

    LookupResult lookup(const std::string& ns, const std::vector<float>& query) {
        const auto q = normalize(query);
        std::lock_guard<std::mutex> lock(mu_);
        double best_sim = -2.0;
        auto best_it = entries_.end();
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->ns != ns || it->unit_vector.size() != q.size()) {
                continue;
            }
            const double sim = dot(q, it->unit_vector);
            if (sim > best_sim) {
                best_sim = sim;
                best_it = it;
            }
        }
        if (best_it != entries_.end() && best_sim >= threshold_) {
            V found = best_it->value;
            entries_.splice(entries_.begin(), entries_, best_it);
            ++hits_;
            return {std::move(found), best_sim};
        }
        ++misses_;
        return {std::nullopt, best_sim > -2.0 ? best_sim : 0.0};
    }

    void store(const std::string& key, const std::string& ns, const std::vector<float>& vec, V value) {
        auto unit = normalize(vec);
        std::lock_guard<std::mutex> lock(mu_);
        auto it = by_key_.find(key);
        if (it != by_key_.end()) {
            it->second->ns = ns;
            it->second->unit_vector = std::move(unit);
            it->second->value = std::move(value);
            entries_.splice(entries_.begin(), entries_, it->second);
            return;
        }
        while (entries_.size() >= capacity_) {
            by_key_.erase(entries_.back().key);
            entries_.pop_back();
            ++evictions_;
        }
        entries_.push_front(Entry{key, ns, std::move(unit), std::move(value)});
        by_key_[key] = entries_.begin();
    }

    std::size_t invalidate_namespace(const std::string& ns) {
        std::lock_guard<std::mutex> lock(mu_);
        std::size_t removed = 0;
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (it->ns == ns) {
                by_key_.erase(it->key);
                it = entries_.erase(it);
                ++removed;
            } else {
                ++it;
            }
        }
        return removed;
    }

    CacheStats stats() const {
        std::lock_guard<std::mutex> lock(mu_);
        return CacheStats{hits_, misses_, evictions_, 0, entries_.size(), capacity_};
    }

private:
    struct Entry {
        std::string key;
        std::string ns;
        std::vector<float> unit_vector;
        V value;
    };

    static std::vector<float> normalize(const std::vector<float>& v) {
        double sum = 0.0;
        for (float x : v) {
            sum += static_cast<double>(x) * static_cast<double>(x);
        }
        std::vector<float> out(v.size(), 0.0f);
        const double n = std::sqrt(sum);
        if (n <= 1e-12) return out;
        const double inv = 1.0 / n;
        for (std::size_t i = 0; i < v.size(); ++i) {
            out[i] = static_cast<float>(static_cast<double>(v[i]) * inv);
        }
        return out;
    }

    static double dot(const std::vector<float>& a, const std::vector<float>& b) noexcept {
        double sum = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            sum += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        }
        return sum;
    }

    std::size_t capacity_;
    double threshold_;
    mutable std::mutex mu_;
    std::list<Entry> entries_;
    std::unordered_map<std::string, typename std::list<Entry>::iterator> by_key_;
    std::uint64_t hits_ = 0;
    std::uint64_t misses_ = 0;
    std::uint64_t evictions_ = 0;
};

}  // namespace collkal::cache
