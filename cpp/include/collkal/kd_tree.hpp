#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace collkal::kd_tree {

struct KDEntry {
    std::string id;
    std::vector<float> vector;
};

struct KDResult {
    std::string id;
    double distance = 0.0;
};

class KDTree {
public:
    explicit KDTree(std::size_t dimension) : dimension_(dimension) {
        if (dimension == 0) {
            throw std::invalid_argument("KDTree dimension must be positive");
        }
    }

    std::size_t size() const noexcept { return entries_.size(); }
    std::size_t dimension() const noexcept { return dimension_; }
    std::size_t depth() const noexcept { return depth_; }

    void build(std::vector<KDEntry> entries) {
        entries_ = std::move(entries);
        for (const auto& e : entries_) {
            if (e.vector.size() != dimension_) {
                throw std::invalid_argument("KDEntry vector dimension mismatch");
            }
        }
        nodes_.clear();
        root_ = npos;
        depth_ = 0;
        if (entries_.empty()) {
            return;
        }
        std::vector<std::size_t> order(entries_.size());
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            order[i] = i;
        }
        root_ = build_recursive(order, 0, order.size(), 0);
    }

    std::vector<KDResult> knn(const std::vector<float>& query, std::size_t k) const {
        if (query.size() != dimension_) {
            throw std::invalid_argument("Query dimension mismatch");
        }
        if (k == 0 || root_ == npos) {
            return {};
        }
        struct HeapItem {
            double dist;
            std::size_t entry_idx;
            bool operator<(const HeapItem& other) const noexcept {
                return dist < other.dist;
            }
        };
        std::priority_queue<HeapItem> best;
        knn_recursive(root_, query, k, best);
        std::vector<KDResult> out;
        out.reserve(best.size());
        while (!best.empty()) {
            const auto item = best.top();
            best.pop();
            out.push_back({entries_[item.entry_idx].id, std::sqrt(item.dist)});
        }
        std::sort(out.begin(), out.end(), [](const KDResult& a, const KDResult& b) {
            if (a.distance != b.distance) return a.distance < b.distance;
            return a.id < b.id;
        });
        return out;
    }

    std::vector<KDResult> radius_search(const std::vector<float>& query, double radius) const {
        if (query.size() != dimension_) {
            throw std::invalid_argument("Query dimension mismatch");
        }
        if (radius < 0.0 || root_ == npos) {
            return {};
        }
        const double radius_sq = radius * radius;
        std::vector<KDResult> out;
        radius_recursive(root_, query, radius_sq, out);
        std::sort(out.begin(), out.end(), [](const KDResult& a, const KDResult& b) {
            if (a.distance != b.distance) return a.distance < b.distance;
            return a.id < b.id;
        });
        return out;
    }

private:
    static constexpr std::size_t npos = std::numeric_limits<std::size_t>::max();

    struct Node {
        std::size_t entry_idx = 0;
        std::size_t axis = 0;
        std::size_t left = npos;
        std::size_t right = npos;
    };

    static double squared_euclidean(const std::vector<float>& a, const std::vector<float>& b) noexcept {
        double sum = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            sum += d * d;
        }
        return sum;
    }

    std::size_t build_recursive(
        std::vector<std::size_t>& order,
        std::size_t begin,
        std::size_t end,
        std::size_t cur_depth) {
        if (begin >= end) {
            return npos;
        }
        depth_ = std::max(depth_, cur_depth + 1);
        const std::size_t axis = cur_depth % dimension_;
        const std::size_t mid = begin + (end - begin) / 2;
        std::nth_element(
            order.begin() + static_cast<std::ptrdiff_t>(begin),
            order.begin() + static_cast<std::ptrdiff_t>(mid),
            order.begin() + static_cast<std::ptrdiff_t>(end),
            [&](std::size_t lhs, std::size_t rhs) {
                return entries_[lhs].vector[axis] < entries_[rhs].vector[axis];
            });
        const std::size_t node_idx = nodes_.size();
        nodes_.push_back({order[mid], axis, npos, npos});
        const std::size_t l = build_recursive(order, begin, mid, cur_depth + 1);
        const std::size_t r = build_recursive(order, mid + 1, end, cur_depth + 1);
        nodes_[node_idx].left = l;
        nodes_[node_idx].right = r;
        return node_idx;
    }

    template <typename MaxHeap>
    void knn_recursive(
        std::size_t node_idx,
        const std::vector<float>& query,
        std::size_t k,
        MaxHeap& best) const {
        if (node_idx == npos) {
            return;
        }
        const Node& node = nodes_[node_idx];
        const auto& pt = entries_[node.entry_idx].vector;
        const double dist_sq = squared_euclidean(query, pt);
        if (best.size() < k) {
            best.push({dist_sq, node.entry_idx});
        } else if (dist_sq < best.top().dist) {
            best.pop();
            best.push({dist_sq, node.entry_idx});
        }

        const double diff = static_cast<double>(query[node.axis]) - static_cast<double>(pt[node.axis]);
        const std::size_t near_child = diff < 0.0 ? node.left : node.right;
        const std::size_t far_child = diff < 0.0 ? node.right : node.left;
        knn_recursive(near_child, query, k, best);
        if (best.size() < k || (diff * diff) <= best.top().dist) {
            knn_recursive(far_child, query, k, best);
        }
    }

    void radius_recursive(
        std::size_t node_idx,
        const std::vector<float>& query,
        double radius_sq,
        std::vector<KDResult>& out) const {
        if (node_idx == npos) {
            return;
        }
        const Node& node = nodes_[node_idx];
        const auto& pt = entries_[node.entry_idx].vector;
        const double dist_sq = squared_euclidean(query, pt);
        if (dist_sq <= radius_sq) {
            out.push_back({entries_[node.entry_idx].id, std::sqrt(dist_sq)});
        }
        const double diff = static_cast<double>(query[node.axis]) - static_cast<double>(pt[node.axis]);
        const std::size_t near_child = diff < 0.0 ? node.left : node.right;
        const std::size_t far_child = diff < 0.0 ? node.right : node.left;
        radius_recursive(near_child, query, radius_sq, out);
        if ((diff * diff) <= radius_sq) {
            radius_recursive(far_child, query, radius_sq, out);
        }
    }

    std::size_t dimension_;
    std::vector<KDEntry> entries_;
    std::vector<Node> nodes_;
    std::size_t root_ = npos;
    std::size_t depth_ = 0;
};

}  // namespace collkal::kd_tree
