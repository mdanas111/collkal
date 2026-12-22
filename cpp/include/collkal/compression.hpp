#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace collkal::compression {

inline std::uint16_t float_to_fp16(float value) noexcept {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const std::int32_t exp = static_cast<std::int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    std::uint32_t mant = bits & 0x007FFFFFu;

    if (((bits >> 23) & 0xFFu) == 0xFFu) {
        return static_cast<std::uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<std::uint16_t>(sign);
        }
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<std::uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | ((mant + 0x00001000u) >> 13));
}

inline float fp16_to_float(std::uint16_t h) noexcept {
    const std::uint32_t sign = (static_cast<std::uint32_t>(h & 0x8000u)) << 16;
    std::uint32_t exp = (h >> 10) & 0x1Fu;
    std::uint32_t mant = h & 0x03FFu;

    if (exp == 0) {
        if (mant == 0) {
            return std::bit_cast<float>(sign);
        }
        while ((mant & 0x0400u) == 0) {
            mant <<= 1;
            --exp;
        }
        ++exp;
        mant &= ~0x0400u;
    } else if (exp == 31) {
        return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13));
    }
    const std::uint32_t bits = sign | ((exp + 112u) << 23) | (mant << 13);
    return std::bit_cast<float>(bits);
}

inline std::uint16_t float_to_bf16(float value) noexcept {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t rounding = 0x7FFFu + ((bits >> 16) & 1u);
    bits += rounding;
    return static_cast<std::uint16_t>(bits >> 16);
}

inline float bf16_to_float(std::uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16);
}

inline std::vector<std::uint16_t> encode_fp16(const std::vector<float>& vec) {
    std::vector<std::uint16_t> out(vec.size());
    for (std::size_t i = 0; i < vec.size(); ++i) {
        out[i] = float_to_fp16(vec[i]);
    }
    return out;
}

inline std::vector<float> decode_fp16(const std::vector<std::uint16_t>& packed) {
    std::vector<float> out(packed.size());
    for (std::size_t i = 0; i < packed.size(); ++i) {
        out[i] = fp16_to_float(packed[i]);
    }
    return out;
}

inline std::vector<std::uint16_t> encode_bf16(const std::vector<float>& vec) {
    std::vector<std::uint16_t> out(vec.size());
    for (std::size_t i = 0; i < vec.size(); ++i) {
        out[i] = float_to_bf16(vec[i]);
    }
    return out;
}

inline std::vector<float> decode_bf16(const std::vector<std::uint16_t>& packed) {
    std::vector<float> out(packed.size());
    for (std::size_t i = 0; i < packed.size(); ++i) {
        out[i] = bf16_to_float(packed[i]);
    }
    return out;
}

struct PackedInt4Vector {
    std::size_t dim = 0;
    float min_val = 0.0f;
    float scale = 1.0f;
    std::vector<std::uint8_t> nibbles;

    std::size_t byte_size() const noexcept {
        return nibbles.size() + sizeof(float) * 2;
    }
};

inline PackedInt4Vector encode_int4(const std::vector<float>& vec) {
    PackedInt4Vector out;
    out.dim = vec.size();
    if (vec.empty()) {
        return out;
    }
    auto [min_it, max_it] = std::minmax_element(vec.begin(), vec.end());
    out.min_val = *min_it;
    const float span = *max_it - *min_it;
    out.scale = span > 1e-12f ? (span / 15.0f) : 1.0f;
    out.nibbles.assign((vec.size() + 1) / 2, 0);
    for (std::size_t i = 0; i < vec.size(); ++i) {
        const float qf = span > 1e-12f ? std::round((vec[i] - out.min_val) / out.scale) : 0.0f;
        const std::uint8_t q = static_cast<std::uint8_t>(std::clamp(qf, 0.0f, 15.0f));
        if ((i & 1u) == 0) {
            out.nibbles[i / 2] |= q;
        } else {
            out.nibbles[i / 2] |= static_cast<std::uint8_t>(q << 4);
        }
    }
    return out;
}

inline std::vector<float> decode_int4(const PackedInt4Vector& packed) {
    std::vector<float> out(packed.dim, 0.0f);
    for (std::size_t i = 0; i < packed.dim; ++i) {
        const std::uint8_t byte = packed.nibbles[i / 2];
        const std::uint8_t q = (i & 1u) == 0 ? (byte & 0x0Fu) : static_cast<std::uint8_t>((byte >> 4) & 0x0Fu);
        out[i] = packed.min_val + static_cast<float>(q) * packed.scale;
    }
    return out;
}

inline std::vector<std::uint8_t> encode_sign_bits(const std::vector<float>& vec) {
    std::vector<std::uint8_t> packed((vec.size() + 7) / 8, 0);
    for (std::size_t i = 0; i < vec.size(); ++i) {
        if (vec[i] >= 0.0f) {
            packed[i / 8] |= static_cast<std::uint8_t>(1u << (i & 7u));
        }
    }
    return packed;
}

inline std::size_t bit_hamming_distance(
    const std::vector<std::uint8_t>& a,
    const std::vector<std::uint8_t>& b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("Packed bit vectors must have equal byte length");
    }
    std::size_t dist = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        dist += static_cast<std::size_t>(std::popcount(static_cast<unsigned int>(a[i] ^ b[i])));
    }
    return dist;
}

struct CodecReport {
    std::string codec;
    std::size_t original_bytes = 0;
    std::size_t compressed_bytes = 0;
    double compression_ratio = 1.0;
    double mse = 0.0;
    double mean_cosine = 1.0;
};

inline double compute_mse(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) {
        return 0.0;
    }
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sum += d * d;
    }
    return sum / static_cast<double>(a.size());
}

inline double compute_cosine(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) {
        return 0.0;
    }
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double x = a[i];
        const double y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if (na <= 1e-24 || nb <= 1e-24) {
        return 0.0;
    }
    return std::clamp(dot / (std::sqrt(na) * std::sqrt(nb)), -1.0, 1.0);
}

inline std::vector<CodecReport> benchmark_codecs(const std::vector<std::vector<float>>& vectors) {
    if (vectors.empty()) {
        return {};
    }
    const std::size_t orig = vectors.size() * vectors.front().size() * sizeof(float);

    auto run_eval = [&](const std::string& name, std::size_t comp, const auto& decode_fn) {
        double mse_sum = 0.0;
        double cos_sum = 0.0;
        for (const auto& v : vectors) {
            const auto rec = decode_fn(v);
            mse_sum += compute_mse(v, rec);
            cos_sum += compute_cosine(v, rec);
        }
        CodecReport rep;
        rep.codec = name;
        rep.original_bytes = orig;
        rep.compressed_bytes = comp;
        rep.compression_ratio = comp > 0 ? static_cast<double>(orig) / static_cast<double>(comp) : 0.0;
        rep.mse = mse_sum / static_cast<double>(vectors.size());
        rep.mean_cosine = cos_sum / static_cast<double>(vectors.size());
        return rep;
    };

    std::size_t int4_bytes = 0;
    for (const auto& v : vectors) {
        int4_bytes += encode_int4(v).byte_size();
    }

    return {
        run_eval("fp16", orig / 2, [](const auto& v) { return decode_fp16(encode_fp16(v)); }),
        run_eval("bf16", orig / 2, [](const auto& v) { return decode_bf16(encode_bf16(v)); }),
        run_eval("int4", int4_bytes, [](const auto& v) { return decode_int4(encode_int4(v)); }),
    };
}

}  // namespace collkal::compression
