#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace collkal::sharding {

inline std::uint64_t fnv1a_64(std::string_view input) noexcept {
    std::uint64_t hash = 14695981039346656037ull;
    for (unsigned char c : input) {
        hash ^= static_cast<std::uint64_t>(c);
        hash *= 1099511628211ull;
    }
    // SplitMix64 avalanche for uniform ring spacing
    hash += 0x9e3779b97f4a7c15ull;
    hash = (hash ^ (hash >> 30)) * 0xbf58476d1ce4e5b9ull;
    hash = (hash ^ (hash >> 27)) * 0x94d049bb133111ebull;
    return hash ^ (hash >> 31);
}

struct ShardPlacement {
    std::string key;
    std::uint64_t token = 0;
    std::string primary;
    std::vector<std::string> replicas;
};

struct RebalanceSummary {
    std::size_t total_keys = 0;
    std::size_t moved_keys = 0;
    double churn_ratio = 0.0;
};

class HashRing {
public:
    explicit HashRing(std::size_t vnodes_per_node = 64) : vnodes_per_node_(vnodes_per_node) {
        if (vnodes_per_node == 0) {
            throw std::invalid_argument("vnodes_per_node must be positive");
        }
    }

    std::size_t node_count() const noexcept { return nodes_.size(); }

    std::vector<std::string> nodes() const {
        std::vector<std::string> out(nodes_.begin(), nodes_.end());
        std::sort(out.begin(), out.end());
        return out;
    }

    void add_node(const std::string& node_id) {
        if (!nodes_.insert(node_id).second) {
            return;
        }
        for (std::size_t i = 0; i < vnodes_per_node_; ++i) {
            std::string vkey = node_id;
            vkey.push_back('#');
            vkey += std::to_string(i);
            const std::uint64_t token = fnv1a_64(vkey);
            ring_.emplace(token, node_id);
        }
    }

    void remove_node(const std::string& node_id) {
        if (nodes_.erase(node_id) == 0) {
            return;
        }
        for (auto it = ring_.begin(); it != ring_.end();) {
            if (it->second == node_id) {
                it = ring_.erase(it);
            } else {
                ++it;
            }
        }
    }

    ShardPlacement locate(const std::string& key, std::size_t replication_factor = 1) const {
        if (ring_.empty()) {
            throw std::runtime_error("HashRing has no active nodes");
        }
        if (replication_factor == 0) {
            throw std::invalid_argument("replication_factor must be positive");
        }
        const std::size_t target = std::min(replication_factor, nodes_.size());
        const std::uint64_t token = fnv1a_64(key);
        auto it = ring_.lower_bound(token);
        if (it == ring_.end()) {
            it = ring_.begin();
        }
        ShardPlacement placement;
        placement.key = key;
        placement.token = token;
        std::unordered_set<std::string> chosen;
        std::size_t visited = 0;
        while (chosen.size() < target && visited < ring_.size()) {
            const std::string& owner = it->second;
            if (chosen.insert(owner).second) {
                if (placement.primary.empty()) {
                    placement.primary = owner;
                } else {
                    placement.replicas.push_back(owner);
                }
            }
            ++it;
            if (it == ring_.end()) {
                it = ring_.begin();
            }
            ++visited;
        }
        return placement;
    }

    std::unordered_map<std::string, std::vector<std::string>> route_batch(
        const std::vector<std::string>& keys) const {
        std::unordered_map<std::string, std::vector<std::string>> buckets;
        for (const auto& n : nodes_) {
            buckets[n] = {};
        }
        for (const auto& k : keys) {
            const auto p = locate(k, 1);
            buckets[p.primary].push_back(k);
        }
        return buckets;
    }

private:
    std::size_t vnodes_per_node_;
    std::unordered_set<std::string> nodes_;
    std::multimap<std::uint64_t, std::string> ring_;
};

inline RebalanceSummary plan_rebalance(
    const HashRing& old_ring,
    const HashRing& new_ring,
    const std::vector<std::string>& keys) {
    RebalanceSummary summary;
    summary.total_keys = keys.size();
    if (keys.empty()) {
        return summary;
    }
    for (const auto& key : keys) {
        if (old_ring.locate(key).primary != new_ring.locate(key).primary) {
            ++summary.moved_keys;
        }
    }
    summary.churn_ratio = static_cast<double>(summary.moved_keys) / static_cast<double>(summary.total_keys);
    return summary;
}

template <typename Item, typename KeyFn, typename ScoreFn>
std::vector<Item> merge_ranked_shards(
    const std::vector<std::vector<Item>>& shard_results,
    KeyFn key_fn,
    ScoreFn score_fn,
    std::size_t top_k,
    bool descending = true) {
    if (top_k == 0) {
        return {};
    }
    std::unordered_map<std::string, std::pair<double, Item>> best;
    for (const auto& list : shard_results) {
        for (const auto& item : list) {
            const std::string id = key_fn(item);
            const double score = static_cast<double>(score_fn(item));
            auto it = best.find(id);
            if (it == best.end()) {
                best.emplace(id, std::make_pair(score, item));
            } else if ((descending && score > it->second.first) ||
                       (!descending && score < it->second.first)) {
                it->second = std::make_pair(score, item);
            }
        }
    }
    std::vector<std::pair<double, Item>> ordered;
    ordered.reserve(best.size());
    for (auto& [_, pair] : best) {
        ordered.push_back(std::move(pair));
    }
    std::sort(ordered.begin(), ordered.end(), [&](const auto& a, const auto& b) {
        return descending ? (a.first > b.first) : (a.first < b.first);
    });
    std::vector<Item> out;
    const std::size_t count = std::min(top_k, ordered.size());
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        out.push_back(std::move(ordered[i].second));
    }
    return out;
}

}  // namespace collkal::sharding
