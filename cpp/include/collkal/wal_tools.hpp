#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "collkal/formats.hpp"

namespace collkal::wal_tools {

constexpr std::uint8_t kWalVersion = 1;
constexpr std::uint8_t kOpUpsert = 1;
constexpr std::uint8_t kOpDelete = 2;
constexpr std::uint8_t kOpCheckpoint = 3;
constexpr std::size_t kHeaderSize = 12;
constexpr std::size_t kCrcSize = 4;

struct WalFrame {
    std::size_t index = 0;
    std::size_t offset = 0;
    std::size_t length = 0;
    std::uint8_t version = 0;
    std::uint8_t op = 0;
    std::uint16_t flags = 0;
    std::vector<std::uint8_t> payload;
    std::uint32_t crc = 0;
};

struct WalScanResult {
    std::size_t total_bytes = 0;
    std::size_t valid_bytes = 0;
    std::vector<WalFrame> frames;
    bool has_corruption = false;
    std::size_t corrupt_offset = 0;
    std::string corrupt_reason;

    bool is_clean() const noexcept { return !has_corruption && valid_bytes == total_bytes; }
    std::size_t trailing_bytes() const noexcept {
        return total_bytes >= valid_bytes ? (total_bytes - valid_bytes) : 0;
    }
};

struct RepairPlan {
    std::string action;  // "none" | "truncate" | "quarantine"
    std::size_t truncate_to = 0;
    std::size_t bytes_dropped = 0;
    std::size_t valid_frames = 0;
};

inline std::vector<std::uint8_t> encode_frame(
    std::uint8_t op,
    const std::string& payload,
    std::uint16_t flags = 0) {
    std::vector<std::uint8_t> out;
    out.reserve(kHeaderSize + payload.size() + kCrcSize);
    out.push_back('C');
    out.push_back('K');
    out.push_back('W');
    out.push_back('L');
    out.push_back(kWalVersion);
    out.push_back(op);
    out.push_back(static_cast<std::uint8_t>(flags & 0xFFu));
    out.push_back(static_cast<std::uint8_t>((flags >> 8) & 0xFFu));
    formats::append_u32_le(out, static_cast<std::uint32_t>(payload.size()));
    for (char ch : payload) {
        out.push_back(static_cast<std::uint8_t>(ch));
    }
    const std::uint32_t crc = formats::crc32_ieee(out.data(), out.size());
    formats::append_u32_le(out, crc);
    return out;
}

inline WalScanResult scan_wal(const std::vector<std::uint8_t>& data) {
    WalScanResult res;
    res.total_bytes = data.size();
    std::size_t offset = 0;
    std::size_t index = 0;

    while (offset < data.size()) {
        const std::size_t remaining = data.size() - offset;
        if (remaining < kHeaderSize) {
            res.has_corruption = true;
            res.corrupt_offset = offset;
            res.corrupt_reason = "truncated_header";
            return res;
        }
        if (data[offset] != 'C' || data[offset + 1] != 'K' ||
            data[offset + 2] != 'W' || data[offset + 3] != 'L') {
            res.has_corruption = true;
            res.corrupt_offset = offset;
            res.corrupt_reason = "invalid_magic";
            return res;
        }
        const std::uint8_t version = data[offset + 4];
        const std::uint8_t op = data[offset + 5];
        const std::uint16_t flags = static_cast<std::uint16_t>(data[offset + 6]) |
                                    static_cast<std::uint16_t>(data[offset + 7] << 8);
        const std::uint32_t payload_len = formats::read_u32_le(data, offset + 8);
        if (version != kWalVersion) {
            res.has_corruption = true;
            res.corrupt_offset = offset;
            res.corrupt_reason = "unsupported_version";
            return res;
        }
        const std::size_t frame_len = kHeaderSize + static_cast<std::size_t>(payload_len) + kCrcSize;
        if (remaining < frame_len) {
            res.has_corruption = true;
            res.corrupt_offset = offset;
            res.corrupt_reason = "truncated_payload";
            return res;
        }
        const std::uint32_t expected_crc = formats::read_u32_le(data, offset + kHeaderSize + payload_len);
        const std::uint32_t actual_crc = formats::crc32_ieee(data.data() + offset, kHeaderSize + payload_len);
        if (expected_crc != actual_crc) {
            res.has_corruption = true;
            res.corrupt_offset = offset;
            res.corrupt_reason = "crc_mismatch";
            return res;
        }
        WalFrame frame;
        frame.index = index++;
        frame.offset = offset;
        frame.length = frame_len;
        frame.version = version;
        frame.op = op;
        frame.flags = flags;
        frame.payload.assign(
            data.begin() + static_cast<std::ptrdiff_t>(offset + kHeaderSize),
            data.begin() + static_cast<std::ptrdiff_t>(offset + kHeaderSize + payload_len));
        frame.crc = expected_crc;
        res.frames.push_back(std::move(frame));
        offset += frame_len;
        res.valid_bytes = offset;
    }
    return res;
}

inline RepairPlan plan_repair(const WalScanResult& scan) {
    if (scan.is_clean()) {
        return {"none", scan.total_bytes, 0, scan.frames.size()};
    }
    if (scan.corrupt_offset == 0 && scan.frames.empty()) {
        return {"quarantine", 0, scan.total_bytes, 0};
    }
    return {"truncate", scan.valid_bytes, scan.trailing_bytes(), scan.frames.size()};
}

inline std::vector<std::uint8_t> simulate_torn_tail(const std::vector<std::uint8_t>& data, std::size_t drop) {
    if (drop >= data.size()) {
        return {};
    }
    return std::vector<std::uint8_t>(data.begin(), data.end() - static_cast<std::ptrdiff_t>(drop));
}

}  // namespace collkal::wal_tools
