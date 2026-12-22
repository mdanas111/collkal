#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <collkal/bm25.hpp>
#include <collkal/collkal.hpp>

namespace collkal::embed {

inline std::vector<float> hash_embed(const std::string& text, std::size_t dimension = 64) {
    if (dimension == 0) throw CollkalError("invalidArgument", "Embedding dimension must be >= 1");
    std::vector<float> vec(dimension, 0.0f);
    const auto tokens = text::tokenize(text);

    auto add = [&](const std::string& feature, float weight) {
        const uint32_t h = crc32_string(feature);
        const std::size_t bucket = h % dimension;
        const float sign = ((h >> 16) & 1u) == 0u ? 1.0f : -1.0f;
        vec[bucket] += sign * weight;
    };

    for (std::size_t i = 0; i < tokens.size(); ++i) {
        const auto& tok = tokens[i];
        add("w:" + tok, 2.5f);
        if (tok.size() >= 3) {
            for (std::size_t p = 0; p + 3 <= tok.size(); ++p) {
                add("c3:" + tok.substr(p, 3), 0.35f);
            }
        }
        if (i + 1 < tokens.size()) {
            add("bg:" + tok + "_" + tokens[i + 1], 1.25f);
        }
    }

    double sum_sq = 0.0;
    for (float x : vec) sum_sq += static_cast<double>(x) * static_cast<double>(x);
    if (sum_sq <= 1e-18) {
        vec[0] = 1.0f;
        return vec;
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(sum_sq));
    for (float& x : vec) x *= inv;
    return vec;
}

inline std::vector<std::pair<float, float>> project_pca_2d(const std::vector<std::vector<float>>& vectors) {
    if (vectors.empty()) return {};
    const std::size_t n = vectors.size();
    const std::size_t dim = vectors.front().size();
    if (n == 1) return {{0.0f, 0.0f}};
    if (dim == 1) {
        std::vector<std::pair<float, float>> out;
        out.reserve(n);
        for (const auto& v : vectors) out.emplace_back(v[0], 0.0f);
        return out;
    }

    std::vector<double> mean(dim, 0.0);
    for (const auto& v : vectors) {
        for (std::size_t d = 0; d < dim; ++d) mean[d] += static_cast<double>(v[d]);
    }
    for (double& m : mean) m /= static_cast<double>(n);

    std::vector<std::vector<double>> centered(n, std::vector<double>(dim, 0.0));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t d = 0; d < dim; ++d) centered[i][d] = static_cast<double>(vectors[i][d]) - mean[d];
    }

    auto power_iter = [&](const std::vector<std::vector<double>>& mat) {
        std::vector<double> v(dim, 0.0);
        double norm = 0.0;
        for (std::size_t d = 0; d < dim; ++d) {
            v[d] = 1.0 / static_cast<double>(d + 1);
            norm += v[d] * v[d];
        }
        norm = std::sqrt(norm);
        for (double& x : v) x /= norm;

        for (int it = 0; it < 24; ++it) {
            std::vector<double> next(dim, 0.0);
            for (const auto& row : mat) {
                double dot = 0.0;
                for (std::size_t d = 0; d < dim; ++d) dot += row[d] * v[d];
                for (std::size_t d = 0; d < dim; ++d) next[d] += dot * row[d];
            }
            double nn = 0.0;
            for (double x : next) nn += x * x;
            nn = std::sqrt(nn);
            if (nn <= 1e-12) break;
            for (double& x : next) x /= nn;
            v = std::move(next);
        }
        return v;
    };

    const auto pc1 = power_iter(centered);
    auto deflated = centered;
    for (auto& row : deflated) {
        double c1 = 0.0;
        for (std::size_t d = 0; d < dim; ++d) c1 += row[d] * pc1[d];
        for (std::size_t d = 0; d < dim; ++d) row[d] -= c1 * pc1[d];
    }
    const auto pc2 = power_iter(deflated);

    std::vector<std::pair<float, float>> coords;
    coords.reserve(n);
    for (const auto& row : centered) {
        double x = 0.0, y = 0.0;
        for (std::size_t d = 0; d < dim; ++d) {
            x += row[d] * pc1[d];
            y += row[d] * pc2[d];
        }
        coords.emplace_back(static_cast<float>(x), static_cast<float>(y));
    }
    return coords;
}

}  // namespace collkal::embed
