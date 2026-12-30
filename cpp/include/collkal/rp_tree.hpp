#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace collkal::rp_tree {

struct SearchResult {
    std::string id;
    double distance = 0.0;
};

class RandomProjectionForest {
public:
    RandomProjectionForest(
        std::size_t dimension,
        std::size_t num_trees = 10,
        std::size_t max_leaf_size = 16,
        std::uint64_t seed = 42)
        : dimension_(dimension),
          num_trees_(num_trees),
          max_leaf_size_(std::max<std::size_t>(1, max_leaf_size)),
          seed_(seed) {
        if (dimension == 0) {
            throw std::invalid_argument("dimension must be positive");
        }
        if (num_trees == 0) {
            throw std::invalid_argument("num_trees must be positive");
        }
    }

    std::size_t size() const noexcept { return ids_.size(); }
    std::size_t dimension() const noexcept { return dimension_; }
    bool built() const noexcept { return !roots_.empty(); }

    void add(std::string id, std::vector<float> vector) {
        if (vector.size() != dimension_) {
            throw std::invalid_argument("Vector dimension mismatch");
        }
        auto it = id_to_idx_.find(id);
        if (it != id_to_idx_.end()) {
            vectors_[it->second] = std::move(vector);
        } else {
            id_to_idx_.emplace(id, ids_.size());
            ids_.push_back(std::move(id));
            vectors_.push_back(std::move(vector));
        }
        roots_.clear();
        nodes_.clear();
    }

    void build() {
        nodes_.clear();
        roots_.clear();
        if (ids_.empty()) {
            return;
        }
        std::vector<std::size_t> all_indices(ids_.size());
        for (std::size_t i = 0; i < ids_.size(); ++i) {
            all_indices[i] = i;
        }
        roots_.reserve(num_trees_);
        for (std::size_t t = 0; t < num_trees_; ++t) {
            std::mt19937_64 rng(seed_ + t * 1000003ull);
            roots_.push_back(build_node(all_indices, 0, rng));
        }
    }

    std::vector<SearchResult> search(
        const std::vector<float>& query,
        std::size_t top_k = 10,
        std::size_t search_k = 0) const {
        if (query.size() != dimension_) {
            throw std::invalid_argument("Query dimension mismatch"); 
        }
        if (top_k == 0 || ids_.empty() || roots_.empty()) {
            return {};
        }
        const std::size_t budget = search_k == 0 ? std::max(top_k * num_trees_ * 4, top_k * 8) : search_k;
        struct QueueItem {
            double margin;
            std::size_t node_idx;
            bool operator<(const QueueItem& other) const noexcept {
                return margin < other.margin;
            }
        };
        std::priority_queue<QueueItem> pq;
        for (std::size_t root : roots_) {
            pq.push({std::numeric_limits<double>::infinity(), root});
        }

        std::unordered_set<std::size_t> candidates;
        while (!pq.empty() && candidates.size() < budget) {
            const auto item = pq.top();
            pq.pop();
            const Node& node = nodes_[item.node_idx];
            if (node.is_leaf) {
                for (std::size_t idx : node.items) {
                    candidates.insert(idx);
                }
            } else {
                const double margin = signed_margin(node, query);
                const std::size_t first = margin >= 0.0 ? node.right : node.left;
                const std::size_t second = margin >= 0.0 ? node.left : node.right;
                pq.push({item.margin, first});
                pq.push({std::min(item.margin, std::abs(margin)), second});
            }
        }

        std::vector<SearchResult> results;
        results.reserve(candidates.size());
        for (std::size_t idx : candidates) {
            results.push_back({ids_[idx], euclidean(query, vectors_[idx])});
        }
        std::sort(results.begin(), results.end(), [](const SearchResult& a, const SearchResult& b) {
            if (a.distance != b.distance) return a.distance < b.distance;
            return a.id < b.id;
        });
        if (results.size() > top_k) {
            results.resize(top_k);
        }
        return results;
    }

    std::size_t node_count() const noexcept { return nodes_.size(); }

private:
    struct Node {
        bool is_leaf = true;
        std::vector<std::size_t> items;
        std::vector<double> normal;
        double offset = 0.0;
        std::size_t left = 0;
        std::size_t right = 0;
    };

    static double euclidean(const std::vector<float>& a, const std::vector<float>& b) noexcept {
        double sum = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            sum += d * d;
        }
        return std::sqrt(sum);
    }

    double signed_margin(const Node& node, const std::vector<float>& vec) const noexcept {
        double dot = 0.0;
        for (std::size_t i = 0; i < dimension_; ++i) {
            dot += node.normal[i] * static_cast<double>(vec[i]);
        }
        return dot - node.offset;
    }

    std::size_t build_node(
        const std::vector<std::size_t>& indices,
        std::size_t depth,
        std::mt19937_64& rng) {
        if (indices.size() <= max_leaf_size_ || depth >= 32) {
            Node leaf;
            leaf.is_leaf = true;
            leaf.items = indices;
            nodes_.push_back(std::move(leaf));
            return nodes_.size() - 1;
        }

        std::uniform_int_distribution<std::size_t> pick(0, indices.size() - 1);
        const std::size_t a_idx = indices[pick(rng)];
        std::size_t b_idx = indices[pick(rng)];
        for (int tries = 0; tries < 5 && b_idx == a_idx; ++tries) {
            b_idx = indices[pick(rng)];
        }
        if (a_idx == b_idx) {
            Node leaf;
            leaf.is_leaf = true;
            leaf.items = indices;
            nodes_.push_back(std::move(leaf));
            return nodes_.size() - 1;
        }

        std::vector<double> normal(dimension_, 0.0);
        double norm_sq = 0.0;
        double offset = 0.0;
        for (std::size_t d = 0; d < dimension_; ++d) {
            const double va = static_cast<double>(vectors_[a_idx][d]);
            const double vb = static_cast<double>(vectors_[b_idx][d]);
            const double diff = vb - va;
            normal[d] = diff;
            norm_sq += diff * diff;
            offset += diff * 0.5 * (va + vb);
        }
        if (norm_sq <= 1e-18) {
            Node leaf;
            leaf.is_leaf = true;
            leaf.items = indices;
            nodes_.push_back(std::move(leaf));
            return nodes_.size() - 1;
        }
        const double inv = 1.0 / std::sqrt(norm_sq);
        for (double& x : normal) {
            x *= inv;
        }
        offset *= inv;

        std::vector<std::size_t> left_idx;
        std::vector<std::size_t> right_idx;
        left_idx.reserve(indices.size() / 2 + 1);
        right_idx.reserve(indices.size() / 2 + 1);
        for (std::size_t idx : indices) {
            double dot = 0.0;
            for (std::size_t d = 0; d < dimension_; ++d) {
                dot += normal[d] * static_cast<double>(vectors_[idx][d]);
            }
            if (dot - offset >= 0.0) {
                right_idx.push_back(idx);
            } else {
                left_idx.push_back(idx);
            }
        }
        if (left_idx.empty() || right_idx.empty()) {
            Node leaf;
            leaf.is_leaf = true;
            leaf.items = indices;
            nodes_.push_back(std::move(leaf));
            return nodes_.size() - 1;
        }

        const std::size_t node_pos = nodes_.size();
        nodes_.push_back(Node{});
        const std::size_t lchild = build_node(left_idx, depth + 1, rng);
        const std::size_t rchild = build_node(right_idx, depth + 1, rng);
        Node& node = nodes_[node_pos];
        node.is_leaf = false;
        node.normal = std::move(normal);
        node.offset = offset;
        node.left = lchild;
        node.right = rchild;
        return node_pos;
    }

    std::size_t dimension_;
    std::size_t num_trees_;
    std::size_t max_leaf_size_;
    std::uint64_t seed_;
    std::vector<std::string> ids_;
    std::vector<std::vector<float>> vectors_;
    std::unordered_map<std::string, std::size_t> id_to_idx_;
    std::vector<Node> nodes_;
    std::vector<std::size_t> roots_;
};

}  // namespace collkal::rp_tree
