#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace collkal::quant {

struct QuantizationStats {
    std::string method;
    std::size_t raw_bytes = 0;
    std::size_t compressed_bytes = 0;
    double compression_ratio = 1.0;
    double mean_squared_error = 0.0;
};

inline float l2_squared_slice(const float* a, const float* b, std::size_t dim) {
    float sum = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        const float d = a[i] - b[i];
        sum += d * d;
    }
    return sum;
}

inline std::vector<std::vector<float>> kmeans_pp(
    const std::vector<std::vector<float>>& vectors,
    std::size_t k,
    std::size_t max_iters = 16,
    uint64_t seed = 42
) {
    if (vectors.empty() || k == 0) return {};
    k = std::min(k, vectors.size());
    const std::size_t dim = vectors.front().size();
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<std::size_t> pick(0, vectors.size() - 1);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    std::vector<std::vector<float>> centroids;
    centroids.reserve(k);
    centroids.push_back(vectors[pick(rng)]);

    std::vector<double> dists(vectors.size(), 0.0);
    while (centroids.size() < k) {
        double total = 0.0;
        for (std::size_t i = 0; i < vectors.size(); ++i) {
            float best = std::numeric_limits<float>::max();
            for (const auto& c : centroids) {
                const float d = l2_squared_slice(vectors[i].data(), c.data(), dim);
                if (d < best) best = d;
            }
            dists[i] = static_cast<double>(best);
            total += dists[i];
        }
        if (total <= 1e-12) {
            centroids.push_back(vectors[pick(rng)]);
            continue;
        }
        const double r = uni(rng) * total;
        double acc = 0.0;
        std::size_t chosen = 0;
        for (std::size_t i = 0; i < dists.size(); ++i) {
            acc += dists[i];
            if (acc >= r) {
                chosen = i;
                break;
            }
        }
        centroids.push_back(vectors[chosen]);
    }

    std::vector<std::size_t> assignments(vectors.size(), 0);
    for (std::size_t iter = 0; iter < max_iters; ++iter) {
        bool changed = false;
        for (std::size_t i = 0; i < vectors.size(); ++i) {
            std::size_t best_c = 0;
            float best_d = std::numeric_limits<float>::max();
            for (std::size_t c = 0; c < k; ++c) {
                const float d = l2_squared_slice(vectors[i].data(), centroids[c].data(), dim);
                if (d < best_d) {
                    best_d = d;
                    best_c = c;
                }
            }
            if (assignments[i] != best_c) {
                assignments[i] = best_c;
                changed = true;
            }
        }
        std::vector<std::vector<double>> sums(k, std::vector<double>(dim, 0.0));
        std::vector<std::size_t> counts(k, 0);
        for (std::size_t i = 0; i < vectors.size(); ++i) {
            const std::size_t c = assignments[i];
            counts[c] += 1;
            for (std::size_t d = 0; d < dim; ++d) {
                sums[c][d] += static_cast<double>(vectors[i][d]);
            }
        }
        for (std::size_t c = 0; c < k; ++c) {
            if (counts[c] == 0) continue;
            const double inv = 1.0 / static_cast<double>(counts[c]);
            for (std::size_t d = 0; d < dim; ++d) {
                centroids[c][d] = static_cast<float>(sums[c][d] * inv);
            }
        }
        if (!changed) break;
    }
    return centroids;
}

class ScalarQuantizer8 {
public:
    explicit ScalarQuantizer8(std::size_t dimension)
        : dim_(dimension), mins_(dimension, 0.0f), scales_(dimension, 1.0f) {
        if (dimension == 0) throw std::invalid_argument("SQ8 dimension must be >= 1");
    }

    void fit(const std::vector<std::vector<float>>& vectors) {
        if (vectors.empty()) throw std::invalid_argument("Cannot fit SQ8 on empty dataset");
        std::fill(mins_.begin(), mins_.end(), std::numeric_limits<float>::max());
        std::vector<float> maxs(dim_, std::numeric_limits<float>::lowest());
        for (const auto& v : vectors) {
            for (std::size_t d = 0; d < dim_; ++d) {
                mins_[d] = std::min(mins_[d], v[d]);
                maxs[d] = std::max(maxs[d], v[d]);
            }
        }
        for (std::size_t d = 0; d < dim_; ++d) {
            scales_[d] = std::max((maxs[d] - mins_[d]) / 255.0f, 1e-12f);
        }
        fitted_ = true;
    }

    std::vector<uint8_t> encode(const std::vector<float>& vec) const {
        if (!fitted_) throw std::logic_error("ScalarQuantizer8 must be fitted before encode");
        std::vector<uint8_t> code(dim_, 0);
        for (std::size_t d = 0; d < dim_; ++d) {
            const float q = std::round((vec[d] - mins_[d]) / scales_[d]);
            const float clamped = std::clamp(q, 0.0f, 255.0f);
            code[d] = static_cast<uint8_t>(clamped);
        }
        return code;
    }

    std::vector<float> decode(const std::vector<uint8_t>& code) const {
        std::vector<float> out(dim_, 0.0f);
        for (std::size_t d = 0; d < dim_; ++d) {
            out[d] = mins_[d] + static_cast<float>(code[d]) * scales_[d];
        }
        return out;
    }

    float distance_l2_sq(const std::vector<float>& query, const std::vector<uint8_t>& code) const {
        float sum = 0.0f;
        for (std::size_t d = 0; d < dim_; ++d) {
            const float diff = query[d] - (mins_[d] + static_cast<float>(code[d]) * scales_[d]);
            sum += diff * diff;
        }
        return sum;
    }

    QuantizationStats evaluate(const std::vector<std::vector<float>>& vectors) const {
        double mse = 0.0;
        for (const auto& v : vectors) {
            const auto rec = decode(encode(v));
            mse += static_cast<double>(l2_squared_slice(v.data(), rec.data(), dim_)) / static_cast<double>(dim_);
        }
        if (!vectors.empty()) mse /= static_cast<double>(vectors.size());
        const std::size_t raw = vectors.size() * dim_ * sizeof(float);
        const std::size_t comp = vectors.size() * dim_ + dim_ * 8;
        return {
            "sq8",
            raw,
            comp,
            comp > 0 ? static_cast<double>(raw) / static_cast<double>(comp) : 1.0,
            mse
        };
    }

    std::size_t dimension() const { return dim_; }
    bool fitted() const { return fitted_; }

private:
    std::size_t dim_;
    std::vector<float> mins_;
    std::vector<float> scales_;
    bool fitted_ = false;
};

class BinaryQuantizer {
public:
    explicit BinaryQuantizer(std::size_t dimension)
        : dim_(dimension),
          num_bytes_((dimension + 7) / 8),
          thresholds_(dimension, 0.0f) {
        if (dimension == 0) throw std::invalid_argument("BQ dimension must be >= 1");
    }

    void fit(const std::vector<std::vector<float>>& vectors) {
        if (vectors.empty()) return;
        std::vector<double> sums(dim_, 0.0);
        for (const auto& v : vectors) {
            for (std::size_t d = 0; d < dim_; ++d) sums[d] += static_cast<double>(v[d]);
        }
        const double inv = 1.0 / static_cast<double>(vectors.size());
        for (std::size_t d = 0; d < dim_; ++d) thresholds_[d] = static_cast<float>(sums[d] * inv);
    }

    std::vector<uint8_t> encode(const std::vector<float>& vec) const {
        std::vector<uint8_t> out(num_bytes_, 0);
        for (std::size_t d = 0; d < dim_; ++d) {
            if (vec[d] >= thresholds_[d]) {
                out[d >> 3] = static_cast<uint8_t>(out[d >> 3] | (1u << (d & 7u)));
            }
        }
        return out;
    }

    static std::size_t hamming_distance(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
        const std::size_t n = std::min(a.size(), b.size());
        std::size_t total = 0;
        for (std::size_t i = 0; i < n; ++i) {
            total += static_cast<std::size_t>(std::popcount(static_cast<unsigned int>(a[i] ^ b[i])));
        }
        return total;
    }

    std::size_t num_bytes() const { return num_bytes_; }

private:
    std::size_t dim_;
    std::size_t num_bytes_;
    std::vector<float> thresholds_;
};

class ProductQuantizer {
public:
    ProductQuantizer(std::size_t dimension, std::size_t subspaces = 8, std::size_t k_sub = 64)
        : dim_(dimension), subspaces_(subspaces), k_sub_(k_sub) {
        if (dimension == 0 || subspaces == 0 || dimension % subspaces != 0) {
            throw std::invalid_argument("dimension must be divisible by subspaces");
        }
        if (k_sub < 2 || k_sub > 256) {
            throw std::invalid_argument("k_sub must be in [2, 256]");
        }
        sub_dim_ = dimension / subspaces;
    }

    void fit(const std::vector<std::vector<float>>& vectors, std::size_t max_iters = 14, uint64_t seed = 42) {
        if (vectors.empty()) throw std::invalid_argument("Cannot fit PQ on empty dataset");
        codebooks_.clear();
        codebooks_.reserve(subspaces_);
        for (std::size_t m = 0; m < subspaces_; ++m) {
            const std::size_t s0 = m * sub_dim_;
            std::vector<std::vector<float>> sub_vecs;
            sub_vecs.reserve(vectors.size());
            for (const auto& v : vectors) {
                sub_vecs.emplace_back(v.begin() + static_cast<std::ptrdiff_t>(s0),
                                      v.begin() + static_cast<std::ptrdiff_t>(s0 + sub_dim_));
            }
            codebooks_.push_back(kmeans_pp(sub_vecs, k_sub_, max_iters, seed + m));
        }
        fitted_ = true;
    }

    std::vector<uint8_t> encode(const std::vector<float>& vec) const {
        if (!fitted_) throw std::logic_error("ProductQuantizer must be fitted before encode");
        std::vector<uint8_t> code(subspaces_, 0);
        for (std::size_t m = 0; m < subspaces_; ++m) {
            const float* sub = vec.data() + m * sub_dim_;
            const auto& cb = codebooks_[m];
            std::size_t best_c = 0;
            float best_d = std::numeric_limits<float>::max();
            for (std::size_t c = 0; c < cb.size(); ++c) {
                const float d = l2_squared_slice(sub, cb[c].data(), sub_dim_);
                if (d < best_d) {
                    best_d = d;
                    best_c = c;
                }
            }
            code[m] = static_cast<uint8_t>(best_c);
        }
        return code;
    }

    std::vector<float> decode(const std::vector<uint8_t>& code) const {
        std::vector<float> out;
        out.reserve(dim_);
        for (std::size_t m = 0; m < subspaces_; ++m) {
            const auto& centroid = codebooks_[m][code[m]];
            out.insert(out.end(), centroid.begin(), centroid.end());
        }
        return out;
    }

    std::vector<std::vector<float>> build_distance_table(const std::vector<float>& query) const {
        std::vector<std::vector<float>> table(subspaces_);
        for (std::size_t m = 0; m < subspaces_; ++m) {
            const float* sub = query.data() + m * sub_dim_;
            const auto& cb = codebooks_[m];
            table[m].resize(cb.size());
            for (std::size_t c = 0; c < cb.size(); ++c) {
                table[m][c] = l2_squared_slice(sub, cb[c].data(), sub_dim_);
            }
        }
        return table;
    }

    static float adc_distance(const std::vector<std::vector<float>>& table, const std::vector<uint8_t>& code) {
        float sum = 0.0f;
        for (std::size_t m = 0; m < code.size(); ++m) {
            sum += table[m][code[m]];
        }
        return sum;
    }

    QuantizationStats evaluate(const std::vector<std::vector<float>>& vectors) const {
        double mse = 0.0;
        for (const auto& v : vectors) {
            const auto rec = decode(encode(v));
            mse += static_cast<double>(l2_squared_slice(v.data(), rec.data(), dim_)) / static_cast<double>(dim_);
        }
        if (!vectors.empty()) mse /= static_cast<double>(vectors.size());
        const std::size_t raw = vectors.size() * dim_ * sizeof(float);
        std::size_t cb_bytes = 0;
        for (const auto& cb : codebooks_) cb_bytes += cb.size() * sub_dim_ * sizeof(float);
        const std::size_t comp = vectors.size() * subspaces_ + cb_bytes;
        return {
            "pq-" + std::to_string(subspaces_) + "x" + std::to_string(k_sub_),
            raw,
            comp,
            comp > 0 ? static_cast<double>(raw) / static_cast<double>(comp) : 1.0,
            mse
        };
    }

    bool fitted() const { return fitted_; }

private:
    std::size_t dim_;
    std::size_t subspaces_;
    std::size_t sub_dim_;
    std::size_t k_sub_;
    std::vector<std::vector<std::vector<float>>> codebooks_;
    bool fitted_ = false;
};

}  // namespace collkal::quant
