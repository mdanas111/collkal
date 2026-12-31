#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace collkal::formats {

inline std::uint32_t crc32_ieee(const std::uint8_t* data, std::size_t len) noexcept {
    std::uint32_t crc = 0xFFFFFFFFu;
    for (std::size_t i = 0; i < len; ++i) {
        crc ^= static_cast<std::uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            const std::uint32_t mask = 0u - (crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

inline void append_u32_le(std::vector<std::uint8_t>& buf, std::uint32_t val) {
    buf.push_back(static_cast<std::uint8_t>(val & 0xFFu));
    buf.push_back(static_cast<std::uint8_t>((val >> 8) & 0xFFu));
    buf.push_back(static_cast<std::uint8_t>((val >> 16) & 0xFFu));
    buf.push_back(static_cast<std::uint8_t>((val >> 24) & 0xFFu));
}

inline std::uint32_t read_u32_le(const std::vector<std::uint8_t>& buf, std::size_t offset) {
    if (offset + 4 > buf.size()) {
        throw std::invalid_argument("Truncated uint32 value");
    }
    return static_cast<std::uint32_t>(buf[offset]) |
           (static_cast<std::uint32_t>(buf[offset + 1]) << 8) |
           (static_cast<std::uint32_t>(buf[offset + 2]) << 16) |
           (static_cast<std::uint32_t>(buf[offset + 3]) << 24);
}

inline void append_f32_le(std::vector<std::uint8_t>& buf, float val) {
    append_u32_le(buf, std::bit_cast<std::uint32_t>(val));
}

inline float read_f32_le(const std::vector<std::uint8_t>& buf, std::size_t offset) {
    return std::bit_cast<float>(read_u32_le(buf, offset));
}

inline std::vector<std::uint8_t> encode_fvecs(const std::vector<std::vector<float>>& vectors) {
    std::vector<std::uint8_t> out;
    if (vectors.empty()) {
        return out;
    }
    const std::size_t dim = vectors.front().size();
    out.reserve(vectors.size() * (4 + dim * 4));
    for (const auto& v : vectors) {
        if (v.size() != dim) {
            throw std::invalid_argument("Inconsistent dimension in encode_fvecs");
        }
        append_u32_le(out, static_cast<std::uint32_t>(dim));
        for (float x : v) {
            append_f32_le(out, x);
        }
    }
    return out;
}

inline std::vector<std::vector<float>> decode_fvecs(const std::vector<std::uint8_t>& bytes) {
    std::vector<std::vector<float>> out;
    std::size_t offset = 0;
    while (offset < bytes.size()) {
        const std::uint32_t dim = read_u32_le(bytes, offset); 
        offset += 4;
        const std::size_t payload = static_cast<std::size_t>(dim) * 4;
        if (offset + payload > bytes.size()) {
            throw std::invalid_argument("Truncated fvecs payload");
        }
        std::vector<float> vec(dim);
        for (std::uint32_t i = 0; i < dim; ++i) {
            vec[i] = read_f32_le(bytes, offset + static_cast<std::size_t>(i) * 4);
        }
        out.push_back(std::move(vec));
        offset += payload;
    }
    return out;
}

inline std::vector<std::uint8_t> encode_ivecs(const std::vector<std::vector<std::int32_t>>& rows) {
    std::vector<std::uint8_t> out;
    for (const auto& row : rows) {
        append_u32_le(out, static_cast<std::uint32_t>(row.size()));
        for (std::int32_t v : row) {
            append_u32_le(out, static_cast<std::uint32_t>(v));
        }
    }
    return out;
}

inline std::vector<std::vector<std::int32_t>> decode_ivecs(const std::vector<std::uint8_t>& bytes) {
    std::vector<std::vector<std::int32_t>> out;
    std::size_t offset = 0;
    while (offset < bytes.size()) {
        const std::uint32_t dim = read_u32_le(bytes, offset);
        offset += 4;
        const std::size_t payload = static_cast<std::size_t>(dim) * 4;
        if (offset + payload > bytes.size()) {
            throw std::invalid_argument("Truncated ivecs payload");
        }
        std::vector<std::int32_t> row(dim);
        for (std::uint32_t i = 0; i < dim; ++i) {
            row[i] = static_cast<std::int32_t>(read_u32_le(bytes, offset + static_cast<std::size_t>(i) * 4));
        }
        out.push_back(std::move(row));
        offset += payload;
    }
    return out;
}

inline std::vector<std::uint8_t> encode_bvecs(const std::vector<std::vector<std::uint8_t>>& vectors) {
    std::vector<std::uint8_t> out;
    for (const auto& v : vectors) {
        append_u32_le(out, static_cast<std::uint32_t>(v.size()));
        out.insert(out.end(), v.begin(), v.end());
    }
    return out;
}

inline std::vector<std::vector<std::uint8_t>> decode_bvecs(const std::vector<std::uint8_t>& bytes) {
    std::vector<std::vector<std::uint8_t>> out;
    std::size_t offset = 0;
    while (offset < bytes.size()) {
        const std::uint32_t dim = read_u32_le(bytes, offset);
        offset += 4;
        if (offset + dim > bytes.size()) {
            throw std::invalid_argument("Truncated bvecs payload");
        }
        out.emplace_back(
            bytes.begin() + static_cast<std::ptrdiff_t>(offset),
            bytes.begin() + static_cast<std::ptrdiff_t>(offset + dim));
        offset += dim;
    }
    return out;
}

struct VectorBundle {
    std::string metric;
    std::uint32_t dimension = 0;
    std::vector<std::string> ids;
    std::vector<std::vector<float>> vectors;
};

// Binary format: "CKV1" + u32 count + u32 dim + u32 metric_len + metric +
//                count * (u32 id_len + id + dim * f32le) + u32 crc32
inline std::vector<std::uint8_t> encode_bundle(const VectorBundle& bundle) {
    if (bundle.ids.size() != bundle.vectors.size()) {
        throw std::invalid_argument("Bundle ids and vectors count mismatch");
    }
    std::vector<std::uint8_t> out;
    out.push_back('C');
    out.push_back('K');
    out.push_back('V');
    out.push_back('1');
    append_u32_le(out, static_cast<std::uint32_t>(bundle.ids.size()));
    append_u32_le(out, bundle.dimension);
    append_u32_le(out, static_cast<std::uint32_t>(bundle.metric.size()));
    for (char ch : bundle.metric) {
        out.push_back(static_cast<std::uint8_t>(ch));
    }
    for (std::size_t i = 0; i < bundle.ids.size(); ++i) {
        if (bundle.vectors[i].size() != bundle.dimension) {
            throw std::invalid_argument("Bundle vector dimension mismatch");
        }
        append_u32_le(out, static_cast<std::uint32_t>(bundle.ids[i].size()));
        for (char ch : bundle.ids[i]) {
            out.push_back(static_cast<std::uint8_t>(ch));
        }
        for (float x : bundle.vectors[i]) {
            append_f32_le(out, x);
        }
    }
    const std::uint32_t crc = crc32_ieee(out.data(), out.size());
    append_u32_le(out, crc);
    return out;
}

inline VectorBundle decode_bundle(const std::vector<std::uint8_t>& bytes) {
    if (bytes.size() < 20) {
        throw std::invalid_argument("Bundle buffer too short");
    }
    const std::size_t body_len = bytes.size() - 4;
    const std::uint32_t expected_crc = read_u32_le(bytes, body_len);
    const std::uint32_t actual_crc = crc32_ieee(bytes.data(), body_len);
    if (expected_crc != actual_crc) {
        throw std::invalid_argument("Bundle CRC-32 mismatch");
    }
    if (bytes[0] != 'C' || bytes[1] != 'K' || bytes[2] != 'V' || bytes[3] != '1') {
        throw std::invalid_argument("Invalid bundle magic");
    }
    std::size_t offset = 4;
    const std::uint32_t count = read_u32_le(bytes, offset);
    offset += 4;
    const std::uint32_t dim = read_u32_le(bytes, offset);
    offset += 4;
    const std::uint32_t metric_len = read_u32_le(bytes, offset);
    offset += 4;
    if (offset + metric_len > body_len) {
        throw std::invalid_argument("Truncated bundle metric");
    }
    VectorBundle bundle;
    bundle.dimension = dim;
    bundle.metric.assign(
        reinterpret_cast<const char*>(bytes.data() + offset),
        metric_len);
    offset += metric_len;
    bundle.ids.reserve(count);
    bundle.vectors.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        const std::uint32_t id_len = read_u32_le(bytes, offset);
        offset += 4;
        if (offset + id_len + static_cast<std::size_t>(dim) * 4 > body_len) {
            throw std::invalid_argument("Truncated bundle record");
        }
        bundle.ids.emplace_back(
            reinterpret_cast<const char*>(bytes.data() + offset),
            id_len);
        offset += id_len;
        std::vector<float> vec(dim);
        for (std::uint32_t d = 0; d < dim; ++d) {
            vec[d] = read_f32_le(bytes, offset + static_cast<std::size_t>(d) * 4);
        }
        offset += static_cast<std::size_t>(dim) * 4;
        bundle.vectors.push_back(std::move(vec));
    }
    return bundle;
}

}  // namespace collkal::formats
