#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cerrno>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <random>
#include <set>
#include <shared_mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <collkal/gpu.hpp>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace collkal {

enum class DistanceMetric { L2, L2Squared, InnerProduct, Cosine };
enum class IndexConfig { Flat, HNSW };
enum class DurabilityLevel { Relaxed, Balanced, Strict };

struct CollkalError : public std::runtime_error {
    std::string code;
    CollkalError(std::string c, const std::string& msg)
        : std::runtime_error(msg), code(std::move(c)) {}
};

struct Point {
    std::string id;
    std::vector<float> vector;
    std::map<std::string, std::string> payload;
};

struct ScoredPoint {
    std::string id;
    float distance = 0.0f;
    std::map<std::string, std::string> payload;
    std::vector<float> vector;
    std::string source = "mutable";
};

enum class FilterOperator { Eq, Neq, Gt, Gte, Lt, Lte, Contains, In };
enum class FilterCombinator { And, Or };

struct FilterCondition {
    std::string key;
    FilterOperator op = FilterOperator::Eq;
    std::string value;
    std::vector<std::string> values;
};

struct MetadataFilter {
    FilterCombinator combinator = FilterCombinator::And;
    std::vector<FilterCondition> conditions;
};

struct HNSWParams {
    std::size_t m = 16;
    std::size_t ef_construction = 200;
    std::size_t ef_search = 64;
};

struct CompactionReport {
    bool compacted = false;
    std::size_t removed_segments = 0;
    std::size_t tombstones_dropped = 0;
    std::size_t live_points = 0;
    uint64_t new_segment_id = 0;
};

struct SearchRequest {
    std::vector<float> vector;
    std::size_t k = 5;
    bool with_payload = false;
    bool with_vector = false;
    std::optional<std::size_t> ef = std::nullopt;
    std::optional<MetadataFilter> filter = std::nullopt;
};

struct CollectionConfig {
    std::string name;
    std::size_t dimension = 0;
    DistanceMetric metric = DistanceMetric::Cosine;
    IndexConfig index = IndexConfig::Flat;
    bool normalize_vectors = false;
    HNSWParams hnsw = {};
};

struct DatabaseConfig {
    DurabilityLevel durability = DurabilityLevel::Balanced;
    std::size_t mutable_segment_max_points = 10000;
    ComputeBackend compute = ComputeBackend::Auto;
};

inline uint32_t crc32_bytes(const uint8_t* data, std::size_t len, uint32_t initial = 0) {
    uint32_t crc = initial ^ 0xFFFFFFFFu;
    for (std::size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 1u) ? (0xEDB88320u ^ (crc >> 1)) : (crc >> 1);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

inline uint32_t crc32_string(const std::string& s) {
    return crc32_bytes(reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

inline std::string metric_to_string(DistanceMetric m) {
    switch (m) {
        case DistanceMetric::L2: return "l2";
        case DistanceMetric::L2Squared: return "l2Squared";
        case DistanceMetric::InnerProduct: return "innerProduct";
        case DistanceMetric::Cosine: return "cosine";
    }
    return "cosine";
}

inline DistanceMetric metric_from_string(const std::string& s) {
    if (s == "l2") return DistanceMetric::L2;
    if (s == "l2Squared") return DistanceMetric::L2Squared;
    if (s == "innerProduct") return DistanceMetric::InnerProduct;
    if (s == "cosine") return DistanceMetric::Cosine;
    throw CollkalError("invalidArgument", "Unknown distance metric: " + s);
}

inline std::string durability_to_string(DurabilityLevel d) {
    switch (d) {
        case DurabilityLevel::Relaxed: return "relaxed";
        case DurabilityLevel::Balanced: return "balanced";
        case DurabilityLevel::Strict: return "strict";
    }
    return "balanced";
}

inline DurabilityLevel durability_from_string(const std::string& s) {
    if (s == "relaxed") return DurabilityLevel::Relaxed;
    if (s == "balanced") return DurabilityLevel::Balanced;
    if (s == "strict") return DurabilityLevel::Strict;
    return DurabilityLevel::Balanced;
}

inline std::string index_to_string(IndexConfig idx) {
    return idx == IndexConfig::HNSW ? "hnsw" : "flat";
}

inline IndexConfig index_from_string(const std::string& s) {
    if (s == "hnsw") return IndexConfig::HNSW;
    if (s == "flat") return IndexConfig::Flat;
    throw CollkalError("invalidArgument", "Unknown index config: " + s);
}

namespace detail {

inline bool is_safe_name(const std::string& name) {
    if (name.empty() || name.size() > 128) return false;
    if (name.find("..") != std::string::npos) return false;
    for (unsigned char c : name) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
        if (!ok) return false;
    }
    return true;
}

inline std::string json_escape(const std::string& s) {
    std::ostringstream os;
    for (unsigned char c : s) {
        switch (c) {
            case '"': os << "\\\""; break;
            case '\\': os << "\\\\"; break;
            case '\n': os << "\\n"; break;
            case '\r': os << "\\r"; break;
            case '\t': os << "\\t"; break;
            default: os << c; break;
        }
    }
    return os.str();
}

inline std::string extract_json_string(const std::string& src, const std::string& key, const std::string& fallback = "") {
    const std::string needle = "\"" + key + "\"";
    auto pos = src.find(needle);
    if (pos == std::string::npos) return fallback;
    pos = src.find(':', pos + needle.size());
    if (pos == std::string::npos) return fallback;
    pos = src.find('"', pos + 1);
    if (pos == std::string::npos) return fallback;
    std::string out;
    for (std::size_t i = pos + 1; i < src.size(); ++i) {
        if (src[i] == '\\' && i + 1 < src.size()) {
            char nxt = src[++i];
            if (nxt == 'n') out.push_back('\n');
            else if (nxt == 'r') out.push_back('\r');
            else if (nxt == 't') out.push_back('\t');
            else out.push_back(nxt);
        } else if (src[i] == '"') {
            return out;
        } else {
            out.push_back(src[i]);
        }
    }
    return fallback;
}

inline std::size_t extract_json_uint(const std::string& src, const std::string& key, std::size_t fallback = 0) {
    const std::string needle = "\"" + key + "\"";
    auto pos = src.find(needle);
    if (pos == std::string::npos) return fallback;
    pos = src.find(':', pos + needle.size());
    if (pos == std::string::npos) return fallback;
    ++pos;
    while (pos < src.size() && (src[pos] == ' ' || src[pos] == '\t' || src[pos] == '\n')) ++pos;
    std::size_t end = pos;
    while (end < src.size() && std::isdigit(static_cast<unsigned char>(src[end]))) ++end;
    if (end == pos) return fallback;
    return static_cast<std::size_t>(std::stoull(src.substr(pos, end - pos)));
}

inline bool extract_json_bool(const std::string& src, const std::string& key, bool fallback = false) {
    const std::string needle = "\"" + key + "\"";
    auto pos = src.find(needle);
    if (pos == std::string::npos) return fallback;
    pos = src.find(':', pos + needle.size());
    if (pos == std::string::npos) return fallback;
    auto tpos = src.find("true", pos);
    auto fpos = src.find("false", pos);
    if (tpos != std::string::npos && (fpos == std::string::npos || tpos < fpos)) return true;
    if (fpos != std::string::npos) return false;
    return fallback;
}

inline std::string escape_field(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case ';': out += "\\;"; break;
            case '=': out += "\\="; break;
            default: out.push_back(static_cast<char>(c)); break;
        }
    }
    return out;
}

inline std::string unescape_field(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\\' && i + 1 < s.size()) {
            const char nxt = s[++i];
            switch (nxt) {
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case '\\': out.push_back('\\'); break;
                case ';': out.push_back(';'); break;
                case '=': out.push_back('='); break;
                default: out.push_back(nxt); break;
            }
        } else {
            out.push_back(s[i]);
        }
    }
    return out;
}

inline void fsync_path(const std::filesystem::path& p, bool ignore_einval = false) {
#if defined(__unix__) || defined(__APPLE__)
    int fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) {
        if (ignore_einval && (errno == EINVAL || errno == EBADF || errno == EACCES)) return;
        throw CollkalError("io", "Failed to open path for fsync: " + p.string() + " (" + std::strerror(errno) + ")");
    }
    int rc = ::fsync(fd);
    int saved_errno = errno;
    ::close(fd);
    if (rc != 0) {
        if (ignore_einval && (saved_errno == EINVAL || saved_errno == EROFS || saved_errno == EBADF)) return;
        throw CollkalError("io", "fsync failed on: " + p.string() + " (" + std::strerror(saved_errno) + ")");
    }
#else
    (void)p;
    (void)ignore_einval;
#endif
}

inline void fsync_parent_dir(const std::filesystem::path& target) {
    const auto parent = target.parent_path();
    if (!parent.empty()) {
        fsync_path(parent, true);
    }
}

inline void write_text_atomic(const std::filesystem::path& target, const std::string& content, bool sync = true) {
    if (!target.parent_path().empty()) {
        std::filesystem::create_directories(target.parent_path());
    }
    auto tmp = target;
    tmp += ".tmp";
    std::error_code rm_ec;
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) throw CollkalError("io", "Failed to open temp file for write: " + tmp.string());
        if (!content.empty()) {
            ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
            if (!ofs) {
                ofs.close();
                std::filesystem::remove(tmp, rm_ec);
                throw CollkalError("io", "Failed to write temp file: " + tmp.string());
            }
        }
        ofs.flush();
        if (!ofs) {
            ofs.close();
            std::filesystem::remove(tmp, rm_ec);
            throw CollkalError("io", "Failed to flush temp file: " + tmp.string());
        }
        ofs.close();
        if (!ofs) {
            std::filesystem::remove(tmp, rm_ec);
            throw CollkalError("io", "Failed to close temp file: " + tmp.string());
        }
    }
    try {
        if (sync) fsync_path(tmp);
        std::filesystem::rename(tmp, target);
        if (sync) fsync_parent_dir(target);
    } catch (...) {
        std::filesystem::remove(tmp, rm_ec);
        throw;
    }
}

inline void append_text_checked(const std::filesystem::path& target, const std::string& content, bool sync = true) {
    if (content.empty()) return;
    if (!target.parent_path().empty()) {
        std::filesystem::create_directories(target.parent_path());
    }
    const bool existed = std::filesystem::exists(target);
#if defined(__unix__) || defined(__APPLE__)
    int fd = ::open(target.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (fd < 0) {
        throw CollkalError("io", "Failed to open WAL for append: " + target.string() + " (" + std::strerror(errno) + ")");
    }
    std::size_t written = 0;
    while (written < content.size()) {
        ssize_t n = ::write(fd, content.data() + written, content.size() - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            int saved = errno;
            ::close(fd);
            throw CollkalError("io", "WAL append write failed: " + std::string(std::strerror(saved)));
        }
        written += static_cast<std::size_t>(n);
    }
    if (sync && ::fsync(fd) != 0) {
        int saved = errno;
        ::close(fd);
        throw CollkalError("io", "WAL fsync failed: " + std::string(std::strerror(saved)));
    }
    if (::close(fd) != 0) {
        throw CollkalError("io", "WAL close failed: " + std::string(std::strerror(errno)));
    }
    if (sync && !existed) fsync_parent_dir(target);
#else
    std::ofstream ofs(target, std::ios::binary | std::ios::app);
    if (!ofs) throw CollkalError("io", "Failed to open WAL for append: " + target.string());
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    ofs.flush();
    if (!ofs) throw CollkalError("io", "WAL append write failed: " + target.string());
    ofs.close();
    if (!ofs) throw CollkalError("io", "WAL close failed: " + target.string());
#endif
}

inline std::string read_text(const std::filesystem::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) throw CollkalError("io", "Failed to read file: " + p.string());
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

inline void validate_finite_vec(const std::vector<float>& v, const std::string& label = "vector") {
    for (float x : v) {
        if (!std::isfinite(x)) {
            throw CollkalError("invalidArgument", "Non-finite float value in " + label);
        }
    }
}

inline std::vector<float> normalize_vec(const std::vector<float>& v) {
    validate_finite_vec(v);
    double sum_sq = 0.0;
    for (float x : v) sum_sq += static_cast<double>(x) * static_cast<double>(x);
    double norm = std::sqrt(sum_sq);
    if (norm == 0.0 || !std::isfinite(norm)) {
        throw CollkalError("zeroVectorNotAllowed", "Zero vector cannot be normalized");
    }
    std::vector<float> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        out[i] = static_cast<float>(static_cast<double>(v[i]) / norm);
    }
    return out;
}

inline float compute_distance(const std::vector<float>& a, const float* b, std::size_t dim, DistanceMetric metric) {
    if (metric == DistanceMetric::L2 || metric == DistanceMetric::L2Squared) {
        float sum = 0.0f;
        for (std::size_t i = 0; i < dim; ++i) {
            float d = a[i] - b[i];
            sum += d * d;
        }
        return metric == DistanceMetric::L2 ? std::sqrt(sum) : sum;
    }
    if (metric == DistanceMetric::InnerProduct) {
        float dot = 0.0f;
        for (std::size_t i = 0; i < dim; ++i) dot += a[i] * b[i];
        return -dot;
    }
    float dot = 0.0f, na = 0.0f, nb = 0.0f;
    for (std::size_t i = 0; i < dim; ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    float denom = std::sqrt(na) * std::sqrt(nb);
    if (denom == 0.0f) return 1.0f;
    return 1.0f - (dot / denom);
}

inline std::string encode_payload_line(const std::map<std::string, std::string>& payload) {
    std::ostringstream os;
    bool first = true;
    for (const auto& [k, v] : payload) {
        if (!first) os << ";";
        first = false;
        os << escape_field(k) << "=" << escape_field(v);
    }
    return os.str();
}

inline std::map<std::string, std::string> decode_payload_line(const std::string& raw) {
    std::map<std::string, std::string> out;
    if (raw.empty()) return out;
    // Split on unescaped ';' and '='
    std::size_t i = 0;
    while (i < raw.size()) {
        std::string key;
        std::string val;
        bool in_val = false;
        while (i < raw.size()) {
            char c = raw[i];
            if (c == '\\' && i + 1 < raw.size()) {
                char nxt = raw[++i];
                char decoded = nxt;
                if (nxt == 'n') decoded = '\n';
                else if (nxt == 'r') decoded = '\r';
                else if (nxt == 't') decoded = '\t';
                if (in_val) val.push_back(decoded);
                else key.push_back(decoded);
                ++i;
            } else if (!in_val && c == '=') {
                in_val = true;
                ++i;
            } else if (c == ';') {
                ++i;
                break;
            } else {
                if (in_val) val.push_back(c);
                else key.push_back(c);
                ++i;
            }
        }
        if (in_val) {
            out[std::move(key)] = std::move(val);
        }
    }
    return out;
}

inline std::string to_lower_copy(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

inline bool try_parse_double(const std::string& s, double& out) {
    if (s.empty()) return false;
    char* end = nullptr;
    const double val = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || !std::isfinite(val)) return false;
    out = val;
    return true;
}

inline bool matches_condition(
    const std::map<std::string, std::string>& payload,
    const FilterCondition& cond
) {
    auto it = payload.find(cond.key);
    if (it == payload.end()) {
        return cond.op == FilterOperator::Neq;
    }
    const std::string& val = it->second;
    switch (cond.op) {
        case FilterOperator::Eq:
            return val == cond.value;
        case FilterOperator::Neq:
            return val != cond.value;
        case FilterOperator::Gt:
        case FilterOperator::Gte:
        case FilterOperator::Lt:
        case FilterOperator::Lte: {
            double lhs = 0.0, rhs = 0.0;
            if (try_parse_double(val, lhs) && try_parse_double(cond.value, rhs)) {
                if (cond.op == FilterOperator::Gt) return lhs > rhs;
                if (cond.op == FilterOperator::Gte) return lhs >= rhs;
                if (cond.op == FilterOperator::Lt) return lhs < rhs;
                return lhs <= rhs;
            }
            if (cond.op == FilterOperator::Gt) return val > cond.value;
            if (cond.op == FilterOperator::Gte) return val >= cond.value;
            if (cond.op == FilterOperator::Lt) return val < cond.value;
            return val <= cond.value;
        }
        case FilterOperator::Contains:
            return to_lower_copy(val).find(to_lower_copy(cond.value)) != std::string::npos;
        case FilterOperator::In:
            if (cond.values.empty()) return val == cond.value;
            return std::find(cond.values.begin(), cond.values.end(), val) != cond.values.end();
    }
    return false;
}

inline bool matches_filter(
    const std::map<std::string, std::string>& payload,
    const std::optional<MetadataFilter>& filter
) {
    if (!filter.has_value() || filter->conditions.empty()) return true;
    if (filter->combinator == FilterCombinator::Or) {
        for (const auto& cond : filter->conditions) {
            if (matches_condition(payload, cond)) return true;
        }
        return false;
    }
    for (const auto& cond : filter->conditions) {
        if (!matches_condition(payload, cond)) return false;
    }
    return true;
}

inline uint32_t write_segment_files(
    const std::filesystem::path& seg_dir,
    uint64_t seg_id,
    std::size_t dimension,
    const std::vector<std::string>& ids,
    const std::vector<float>& flat_vectors,
    const std::vector<std::map<std::string, std::string>>& payloads,
    const std::vector<std::string>& tombstones
) {
    std::filesystem::create_directories(seg_dir);

    // Serialize Float32LE byte-by-byte with IEEE CRC-32 trailer (avoids GCC 12 -Wstringop-overflow)
    const std::size_t raw_bytes = flat_vectors.size() * sizeof(float);
    std::vector<uint8_t> buf(raw_bytes + 4, 0);
    for (std::size_t i = 0; i < flat_vectors.size(); ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &flat_vectors[i], sizeof(uint32_t));
        const std::size_t off = i * 4;
        buf[off + 0] = static_cast<uint8_t>(bits & 0xFF);
        buf[off + 1] = static_cast<uint8_t>((bits >> 8) & 0xFF);
        buf[off + 2] = static_cast<uint8_t>((bits >> 16) & 0xFF);
        buf[off + 3] = static_cast<uint8_t>((bits >> 24) & 0xFF);
    }
    const uint32_t vec_crc = crc32_bytes(buf.data(), raw_bytes);
    buf[raw_bytes + 0] = static_cast<uint8_t>(vec_crc & 0xFF);
    buf[raw_bytes + 1] = static_cast<uint8_t>((vec_crc >> 8) & 0xFF);
    buf[raw_bytes + 2] = static_cast<uint8_t>((vec_crc >> 16) & 0xFF);
    buf[raw_bytes + 3] = static_cast<uint8_t>((vec_crc >> 24) & 0xFF);

    {
        auto tmp = seg_dir / "VECTORS.bin.tmp";
        std::error_code rm_ec;
        {
            std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
            if (!ofs) throw CollkalError("io", "Failed to open VECTORS.bin.tmp for write");
            ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
            if (!ofs) {
                ofs.close();
                std::filesystem::remove(tmp, rm_ec);
                throw CollkalError("io", "Failed to write VECTORS.bin.tmp");
            }
            ofs.flush();
            if (!ofs) {
                ofs.close();
                std::filesystem::remove(tmp, rm_ec);
                throw CollkalError("io", "Failed to flush VECTORS.bin.tmp");
            }
            ofs.close();
            if (!ofs) {
                std::filesystem::remove(tmp, rm_ec);
                throw CollkalError("io", "Failed to close VECTORS.bin.tmp");
            }
        }
        try {
            fsync_path(tmp);
            std::filesystem::rename(tmp, seg_dir / "VECTORS.bin");
            fsync_parent_dir(seg_dir / "VECTORS.bin");
        } catch (...) {
            std::filesystem::remove(tmp, rm_ec);
            throw;
        }
    }

    std::ostringstream ids_os, pay_os, tomb_os;
    for (const auto& id : ids) ids_os << escape_field(id) << "\n";
    for (const auto& p : payloads) pay_os << encode_payload_line(p) << "\n";
    for (const auto& t : tombstones) tomb_os << escape_field(t) << "\n";

    const std::string ids_str = ids_os.str();
    const std::string pay_str = pay_os.str();
    const std::string tomb_str = tomb_os.str();

    write_text_atomic(seg_dir / "IDS.bin", ids_str);
    write_text_atomic(seg_dir / "PAYLOAD.bin", pay_str);
    write_text_atomic(seg_dir / "TOMBSTONES.bin", tomb_str);

    std::ostringstream smeta;
    smeta << "{\n"
          << "  \"formatVersion\": 1,\n"
          << "  \"engineFormat\": \"cpp-tsv-v1\",\n"
          << "  \"segmentId\": " << seg_id << ",\n"
          << "  \"dimension\": " << dimension << ",\n"
          << "  \"rowCount\": " << ids.size() << ",\n"
          << "  \"vectorsCrc32\": " << vec_crc << ",\n"
          << "  \"idsCrc32\": " << crc32_string(ids_str) << ",\n"
          << "  \"payloadsCrc32\": " << crc32_string(pay_str) << ",\n"
          << "  \"tombstonesCrc32\": " << crc32_string(tomb_str) << "\n"
          << "}\n";
    write_text_atomic(seg_dir / "SEGMENT_META.json", smeta.str());
    return vec_crc;
}

class HNSWIndex {
public:
    HNSWIndex(std::size_t dimension, DistanceMetric metric, HNSWParams params = {})
        : dim_(dimension),
          metric_(metric),
          m_(std::max<std::size_t>(2, params.m)),
          m_max0_(std::max<std::size_t>(4, params.m * 2)),
          ef_construction_(std::max<std::size_t>(16, params.ef_construction)),
          ef_search_(std::max<std::size_t>(8, params.ef_search)),
          level_mult_(1.0 / std::log(static_cast<double>(std::max<std::size_t>(2, params.m)))),
          rng_(42u) {}

    void clear() {
        nodes_.clear();
        id_to_slot_.clear();
        entry_point_.reset();
        max_level_ = -1;
    }

    void upsert(const std::string& id, const std::vector<float>& vec) {
        if (vec.size() != dim_) {
            throw CollkalError("invalidDimension", "HNSW vector dimension mismatch");
        }
        auto existing = id_to_slot_.find(id);
        if (existing != id_to_slot_.end()) {
            nodes_[existing->second].deleted = true;
            id_to_slot_.erase(existing);
        }

        const int level = sample_level();
        const uint32_t slot = static_cast<uint32_t>(nodes_.size());
        Node node;
        node.id = id;
        node.vector = vec;
        node.level = level;
        node.deleted = false;
        node.neighbors.resize(static_cast<std::size_t>(level) + 1);
        nodes_.push_back(std::move(node));
        id_to_slot_[id] = slot;

        if (!entry_point_.has_value()) {
            entry_point_ = slot;
            max_level_ = level;
            return;
        }

        uint32_t curr = *entry_point_;
        float curr_dist = compute_distance(vec, nodes_[curr].vector.data(), dim_, metric_);

        for (int lc = max_level_; lc > level; --lc) {
            greedy_descend(vec, curr, curr_dist, lc);
        }

        const int top_connect = std::min(level, max_level_);
        for (int lc = top_connect; lc >= 0; --lc) {
            auto candidates = search_layer(vec, curr, ef_construction_, lc);
            const std::size_t max_deg = (lc == 0) ? m_max0_ : m_;
            std::vector<DistSlot> filtered;
            filtered.reserve(candidates.size());
            for (const auto& ds : candidates) {
                if (ds.second != slot) filtered.push_back(ds);
            }
            // HNSW Algorithm 4: SELECT-NEIGHBORS-HEURISTIC (diversity + keepPrunedConnections)
            std::vector<uint32_t> selected = select_neighbors_heuristic(filtered, max_deg);
            nodes_[slot].neighbors[static_cast<std::size_t>(lc)] = selected;

            for (uint32_t nb : selected) {
                auto& nb_links = nodes_[nb].neighbors[static_cast<std::size_t>(lc)];
                if (std::find(nb_links.begin(), nb_links.end(), slot) == nb_links.end()) {
                    nb_links.push_back(slot);
                }
                if (nb_links.size() > max_deg) {
                    const std::vector<float>& nb_vec = nodes_[nb].vector;
                    std::vector<DistSlot> nb_cands;
                    nb_cands.reserve(nb_links.size());
                    for (uint32_t link_slot : nb_links) {
                        nb_cands.emplace_back(
                            compute_distance(nb_vec, nodes_[link_slot].vector.data(), dim_, metric_),
                            link_slot
                        );
                    }
                    std::sort(nb_cands.begin(), nb_cands.end(), [](const DistSlot& a, const DistSlot& b) {
                        if (a.first != b.first) return a.first < b.first;
                        return a.second < b.second;
                    });
                    nb_links = select_neighbors_heuristic(nb_cands, max_deg);
                }
            }

            if (!candidates.empty()) {
                curr = candidates.front().second;
            }
        }

        if (level > max_level_) {
            entry_point_ = slot;
            max_level_ = level;
        }
    }

    void remove(const std::string& id) {
        auto it = id_to_slot_.find(id);
        if (it == id_to_slot_.end()) return;
        nodes_[it->second].deleted = true;
        id_to_slot_.erase(it);
    }

    template <typename FilterPred>
    std::vector<std::pair<float, std::string>> search(
        const std::vector<float>& query,
        std::size_t k,
        std::optional<std::size_t> ef_override,
        bool has_filter,
        FilterPred&& accept_id
    ) const {
        if (!entry_point_.has_value() || id_to_slot_.empty() || k == 0) return {};

        uint32_t curr = *entry_point_;
        float curr_dist = compute_distance(query, nodes_[curr].vector.data(), dim_, metric_);
        for (int lc = max_level_; lc > 0; --lc) {
            greedy_descend(query, curr, curr_dist, lc);
        }

        std::size_t ef = std::max(k, ef_override.value_or(ef_search_));
        if (has_filter) {
            ef = std::min(nodes_.size(), std::max(ef * 4, k * 8));
        } else {
            ef = std::min(nodes_.size(), ef);
        }

        auto layer0 = search_layer(query, curr, ef, 0);
        std::vector<std::pair<float, std::string>> results;
        results.reserve(k);
        for (const auto& [dist, slot] : layer0) {
            const auto& node = nodes_[slot];
            if (node.deleted) continue;
            if (has_filter && !accept_id(node.id)) continue;
            results.emplace_back(dist, node.id);
            if (results.size() >= k) break;
        }

        // If filtered HNSW beam search didn't collect enough matching points, fall back to exact live scan.
        if (has_filter && results.size() < k) {
            results.clear();
            results.reserve(id_to_slot_.size());
            for (const auto& [id, slot] : id_to_slot_) {
                const auto& node = nodes_[slot];
                if (node.deleted) continue;
                if (!accept_id(id)) continue;
                const float dist = compute_distance(query, node.vector.data(), dim_, metric_);
                results.emplace_back(dist, id);
            }
            std::sort(results.begin(), results.end(), [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first < b.first;
                return a.second < b.second;
            });
            if (results.size() > k) results.resize(k);
        }
        return results;
    }

private:
    struct Node {
        std::string id;
        std::vector<float> vector;
        int level = 0;
        bool deleted = false;
        std::vector<std::vector<uint32_t>> neighbors;
    };

    using DistSlot = std::pair<float, uint32_t>;

    std::size_t dim_;
    DistanceMetric metric_;
    std::size_t m_;
    std::size_t m_max0_;
    std::size_t ef_construction_;
    std::size_t ef_search_;
    double level_mult_;
    std::mt19937_64 rng_;
    std::vector<Node> nodes_;
    std::unordered_map<std::string, uint32_t> id_to_slot_;
    std::optional<uint32_t> entry_point_;
    int max_level_ = -1;

    int sample_level() {
        std::uniform_real_distribution<double> dist(1e-9, 1.0);
        const double r = dist(rng_);
        return static_cast<int>(-std::log(r) * level_mult_);
    }

    std::vector<uint32_t> select_neighbors_heuristic(
        const std::vector<DistSlot>& sorted_candidates,
        std::size_t max_deg
    ) const {
        std::vector<uint32_t> selected;
        std::vector<uint32_t> discarded;
        selected.reserve(std::min(max_deg, sorted_candidates.size()));
        for (const auto& [dist_q, cand] : sorted_candidates) {
            if (selected.size() >= max_deg) break;
            const auto& cand_vec = nodes_[cand].vector;
            bool diverse = true;
            for (uint32_t chosen : selected) {
                const float d_ec = compute_distance(cand_vec, nodes_[chosen].vector.data(), dim_, metric_);
                if (d_ec < dist_q) {
                    diverse = false;
                    break;
                }
            }
            if (diverse) {
                selected.push_back(cand);
            } else {
                discarded.push_back(cand);
            }
        }
        if (selected.size() < max_deg) {
            for (uint32_t cand : discarded) {
                selected.push_back(cand);
                if (selected.size() >= max_deg) break;
            }
        }
        return selected;
    }

    void greedy_descend(const std::vector<float>& query, uint32_t& curr, float& curr_dist, int layer) const {
        bool improved = true;
        while (improved) {
            improved = false;
            if (static_cast<std::size_t>(layer) >= nodes_[curr].neighbors.size()) break;
            for (uint32_t nb : nodes_[curr].neighbors[static_cast<std::size_t>(layer)]) {
                const float d = compute_distance(query, nodes_[nb].vector.data(), dim_, metric_);
                if (d < curr_dist) {
                    curr_dist = d;
                    curr = nb;
                    improved = true;
                }
            }
        }
    }

    std::vector<DistSlot> search_layer(
        const std::vector<float>& query,
        uint32_t entry,
        std::size_t ef,
        int layer
    ) const {
        std::vector<uint8_t> visited(nodes_.size(), 0);
        auto min_cmp = [](const DistSlot& a, const DistSlot& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second > b.second;
        };
        auto max_cmp = [](const DistSlot& a, const DistSlot& b) {
            if (a.first != b.first) return a.first < b.first;
            return a.second < b.second;
        };
        std::priority_queue<DistSlot, std::vector<DistSlot>, decltype(min_cmp)> candidates(min_cmp);
        std::priority_queue<DistSlot, std::vector<DistSlot>, decltype(max_cmp)> results(max_cmp);

        const float entry_dist = compute_distance(query, nodes_[entry].vector.data(), dim_, metric_);
        visited[entry] = 1;
        candidates.emplace(entry_dist, entry);
        results.emplace(entry_dist, entry);

        while (!candidates.empty()) {
            const auto [c_dist, c_slot] = candidates.top();
            candidates.pop();
            if (results.size() >= ef && c_dist > results.top().first) {
                break;
            }
            if (static_cast<std::size_t>(layer) >= nodes_[c_slot].neighbors.size()) continue;
            for (uint32_t nb : nodes_[c_slot].neighbors[static_cast<std::size_t>(layer)]) {
                if (visited[nb]) continue;
                visited[nb] = 1;
                const float nb_dist = compute_distance(query, nodes_[nb].vector.data(), dim_, metric_);
                if (results.size() < ef || nb_dist < results.top().first) {
                    candidates.emplace(nb_dist, nb);
                    results.emplace(nb_dist, nb);
                    if (results.size() > ef) {
                        results.pop();
                    }
                }
            }
        }

        std::vector<DistSlot> out;
        out.reserve(results.size());
        while (!results.empty()) {
            out.push_back(results.top());
            results.pop();
        }
        std::sort(out.begin(), out.end(), [](const DistSlot& a, const DistSlot& b) {
            if (a.first != b.first) return a.first < b.first;
            return a.second < b.second;
        });
        return out;
    }
};

}  // namespace detail

class Collection {
public:
    Collection(
        std::filesystem::path root,
        CollectionConfig cfg,
        DurabilityLevel durability,
        uint64_t next_segment_id = 1,
        std::size_t mutable_segment_max_points = 10000
    ) : root_(std::move(root)),
        config_(std::move(cfg)),
        durability_(durability),
        next_segment_id_(next_segment_id),
        mutable_segment_max_points_(mutable_segment_max_points) {
        if (!detail::is_safe_name(config_.name)) {
            throw CollkalError("invalidArgument", "Invalid collection name: " + config_.name);
        }
        if (config_.dimension == 0) {
            throw CollkalError("invalidArgument", "Collection dimension must be >= 1");
        }
        coll_dir_ = root_ / "collections" / config_.name;
        wal_path_ = coll_dir_ / "wal" / "wal.log";
        manifest_path_ = coll_dir_ / "MANIFEST.json";
        meta_path_ = coll_dir_ / "COLL_META.json";

        if (config_.index == IndexConfig::HNSW) {
            hnsw_ = std::make_unique<detail::HNSWIndex>(config_.dimension, config_.metric, config_.hnsw);
        }

        load_sealed();
        replay_wal();
        if (hnsw_) rebuild_hnsw();
    }

    const CollectionConfig& config() const { return config_; }
    const std::string& name() const { return config_.name; }

    void upsert(const std::vector<Point>& points) {
        std::unique_lock<std::shared_mutex> lock(mu_);
        ensure_open();
        std::string wal_batch;
        std::vector<std::string> new_lines;
        new_lines.reserve(points.size());
        struct Staged {
            std::string id;
            std::vector<float> vec;
            std::map<std::string, std::string> payload;
        };
        std::vector<Staged> staged;
        staged.reserve(points.size());

        for (const auto& pt : points) {
            if (pt.id.empty() || pt.id.size() > 512) {
                throw CollkalError("invalidPointID", "Invalid point ID");
            }
            if (pt.vector.size() != config_.dimension) {
                throw CollkalError("invalidDimension", "Vector dimension mismatch for " + pt.id);
            }
            detail::validate_finite_vec(pt.vector, "point '" + pt.id + "'");
            std::vector<float> vec = config_.normalize_vectors ? detail::normalize_vec(pt.vector) : pt.vector;
            std::string line = format_wal_upsert(pt.id, vec, pt.payload);
            wal_batch += line;
            wal_batch.push_back('\n');
            new_lines.push_back(std::move(line));
            staged.push_back(Staged{pt.id, std::move(vec), pt.payload});
        }

        if (!wal_batch.empty()) {
            detail::append_text_checked(wal_path_, wal_batch, durability_ == DurabilityLevel::Strict);
        }
        for (auto& line : new_lines) {
            wal_lines_.push_back(std::move(line));
        }
        for (auto& st : staged) {
            if (hnsw_) hnsw_->upsert(st.id, st.vec);
            id_index_[st.id] = Location{false, 0, 0};
            epoch_tombstones_.erase(st.id);
            mutable_[std::move(st.id)] = Entry{std::move(st.vec), std::move(st.payload)};
        }

        if (mutable_segment_max_points_ > 0 && mutable_.size() >= mutable_segment_max_points_) {
            seal_locked();
        }
    }

    void remove(const std::vector<std::string>& ids) {
        std::unique_lock<std::shared_mutex> lock(mu_);
        ensure_open();
        std::string wal_batch;
        std::vector<std::string> new_lines;
        new_lines.reserve(ids.size());
        for (const auto& id : ids) {
            std::string line = format_wal_delete(id);
            wal_batch += line;
            wal_batch.push_back('\n');
            new_lines.push_back(std::move(line));
        }
        if (!wal_batch.empty()) {
            detail::append_text_checked(wal_path_, wal_batch, durability_ == DurabilityLevel::Strict);
        }
        for (auto& line : new_lines) wal_lines_.push_back(std::move(line));
        for (const auto& id : ids) {
            auto it = id_index_.find(id);
            if (it != id_index_.end()) {
                if (!it->second.is_sealed) mutable_.erase(id);
                id_index_.erase(it);
            }
            if (hnsw_) hnsw_->remove(id);
            for (const auto& seg : sealed_) {
                if (std::find(seg.ids.begin(), seg.ids.end(), id) != seg.ids.end()) {
                    epoch_tombstones_.insert(id);
                    break;
                }
            }
        }
    }

    std::size_t count() const {
        std::shared_lock<std::shared_mutex> lock(mu_);
        return id_index_.size();
    }

    std::vector<ScoredPoint> search(const SearchRequest& req) const {
        std::shared_lock<std::shared_mutex> lock(mu_);
        if (req.vector.size() != config_.dimension) {
            throw CollkalError("invalidDimension", "Query dimension mismatch");
        }
        if (req.k == 0) {
            throw CollkalError("invalidArgument", "k must be >= 1");
        }
        detail::validate_finite_vec(req.vector, "query vector");
        if (id_index_.empty()) return {};

        std::vector<float> query = config_.normalize_vectors ? detail::normalize_vec(req.vector) : req.vector;
        const bool has_filter = req.filter.has_value() && !req.filter->conditions.empty();

        if (hnsw_) {
            auto hits = hnsw_->search(
                query,
                req.k,
                req.ef,
                has_filter,
                [&](const std::string& id) {
                    const auto* payload = lookup_payload(id);
                    return payload != nullptr && detail::matches_filter(*payload, req.filter);
                }
            );
            std::vector<ScoredPoint> out;
            out.reserve(hits.size());
            for (const auto& [dist, id] : hits) {
                auto loc_it = id_index_.find(id);
                if (loc_it == id_index_.end()) continue;
                ScoredPoint sp;
                sp.id = id;
                sp.distance = dist;
                sp.source = loc_it->second.is_sealed
                    ? ("seg-" + std::to_string(loc_it->second.segment_id) + ":hnsw")
                    : "mutable:hnsw";
                if (req.with_payload) {
                    if (const auto* payload = lookup_payload(id)) sp.payload = *payload;
                }
                if (req.with_vector) {
                    sp.vector = lookup_vector(id);
                }
                out.push_back(std::move(sp));
            }
            return out;
        }

        std::vector<ScoredPoint> candidates;
        candidates.reserve(id_index_.size());

        const int metric_code = static_cast<int>(config_.metric);
        for (const auto& seg : sealed_) {
            const std::size_t row_count = seg.ids.size();
            std::vector<float> gpu_dists;
            bool used_gpu = false;
            if (row_count >= 64) {
                gpu_dists.resize(row_count);
                used_gpu = gpu_batch_distances(
                    query.data(),
                    seg.vectors.data(),
                    gpu_dists.data(),
                    row_count,
                    config_.dimension,
                    metric_code
                );
            }
            for (std::size_t row = 0; row < row_count; ++row) {
                const auto& id = seg.ids[row];
                auto it = id_index_.find(id);
                if (it == id_index_.end() || !it->second.is_sealed ||
                    it->second.segment_id != seg.id || it->second.row != row) {
                    continue;
                }
                if (has_filter && !detail::matches_filter(seg.payloads[row], req.filter)) {
                    continue;
                }
                const float* row_ptr = &seg.vectors[row * config_.dimension];
                float dist = used_gpu
                    ? gpu_dists[row]
                    : detail::compute_distance(query, row_ptr, config_.dimension, config_.metric);
                ScoredPoint sp;
                sp.id = id;
                sp.distance = dist;
                sp.source = used_gpu ? ("seg-" + std::to_string(seg.id) + ":cuda") : ("seg-" + std::to_string(seg.id));
                if (req.with_payload) sp.payload = seg.payloads[row];
                if (req.with_vector) {
                    sp.vector.assign(row_ptr, row_ptr + config_.dimension);
                }
                candidates.push_back(std::move(sp));
            }
        }

        for (const auto& [id, entry] : mutable_) {
            auto it = id_index_.find(id);
            if (it == id_index_.end() || it->second.is_sealed) continue;
            if (has_filter && !detail::matches_filter(entry.payload, req.filter)) continue;
            float dist = detail::compute_distance(query, entry.vector.data(), config_.dimension, config_.metric);
            ScoredPoint sp;
            sp.id = id;
            sp.distance = dist;
            sp.source = "mutable";
            if (req.with_payload) sp.payload = entry.payload;
            if (req.with_vector) sp.vector = entry.vector;
            candidates.push_back(std::move(sp));
        }

        std::sort(candidates.begin(), candidates.end(), [](const ScoredPoint& a, const ScoredPoint& b) {
            if (a.distance != b.distance) return a.distance < b.distance;
            return a.id < b.id;
        });

        if (candidates.size() > req.k) candidates.resize(req.k);
        return candidates;
    }

    bool seal() {
        std::unique_lock<std::shared_mutex> lock(mu_);
        ensure_open();
        return seal_locked();
    }

    CompactionReport compact() {
        std::unique_lock<std::shared_mutex> lock(mu_);
        ensure_open();
        CompactionReport report;
        if (!mutable_.empty() || !epoch_tombstones_.empty()) {
            seal_locked();
        }
        if (sealed_.empty()) {
            report.live_points = id_index_.size();
            return report;
        }

        std::size_t total_rows = 0;
        std::size_t total_tombstones = 0;
        for (const auto& seg : sealed_) {
            total_rows += seg.ids.size();
            total_tombstones += seg.tombstones.size();
        }
        const std::size_t live_count = id_index_.size();
        const std::size_t dead_rows = total_rows > live_count ? (total_rows - live_count) : 0;

        if (sealed_.size() == 1 && dead_rows == 0 && total_tombstones == 0) {
            report.live_points = live_count;
            report.new_segment_id = sealed_.front().id;
            return report;
        }

        const std::vector<uint64_t> old_seg_ids = manifest_seg_ids_;
        std::vector<std::string> ids;
        std::vector<float> flat_vectors;
        std::vector<std::map<std::string, std::string>> payloads;
        ids.reserve(live_count);
        flat_vectors.reserve(live_count * config_.dimension);
        payloads.reserve(live_count);

        for (const auto& [id, loc] : id_index_) {
            if (!loc.is_sealed) continue;
            const auto* seg = find_sealed(loc.segment_id);
            if (!seg || loc.row >= seg->ids.size()) continue;
            const float* row_ptr = &seg->vectors[loc.row * config_.dimension];
            ids.push_back(id);
            flat_vectors.insert(flat_vectors.end(), row_ptr, row_ptr + config_.dimension);
            payloads.push_back(seg->payloads[loc.row]);
        }

        const uint64_t new_seg_id = next_segment_id_++;
        persist_meta();

        std::ostringstream dir_ss;
        dir_ss << "seg-" << std::setw(6) << std::setfill('0') << new_seg_id;
        auto seg_dir = coll_dir_ / "segments" / dir_ss.str();

        detail::write_segment_files(
            seg_dir,
            new_seg_id,
            config_.dimension,
            ids,
            flat_vectors,
            payloads,
            {}
        );

        manifest_seg_ids_ = {new_seg_id};
        manifest_generation_ += 1;
        manifest_wal_epoch_ += 1;
        persist_manifest();

        for (uint64_t old_id : old_seg_ids) {
            if (old_id == new_seg_id) continue;
            std::ostringstream old_ss;
            old_ss << "seg-" << std::setw(6) << std::setfill('0') << old_id;
            std::error_code ec;
            std::filesystem::remove_all(coll_dir_ / "segments" / old_ss.str(), ec);
        }

        SealedSegment compacted;
        compacted.id = new_seg_id;
        compacted.ids = std::move(ids);
        compacted.vectors = std::move(flat_vectors);
        compacted.payloads = std::move(payloads);

        sealed_.clear();
        id_index_.clear();
        for (std::size_t r = 0; r < compacted.ids.size(); ++r) {
            id_index_[compacted.ids[r]] = Location{true, new_seg_id, r};
        }
        sealed_.push_back(std::move(compacted));
        if (hnsw_) rebuild_hnsw();

        report.compacted = true;
        report.removed_segments = old_seg_ids.size();
        report.tombstones_dropped = dead_rows + total_tombstones;
        report.live_points = id_index_.size();
        report.new_segment_id = new_seg_id;
        return report;
    }

    void checkpoint() {
        std::unique_lock<std::shared_mutex> lock(mu_);
        ensure_open();
        if (!mutable_.empty() || !epoch_tombstones_.empty()) {
            seal_locked();
            return;
        }
        if (std::filesystem::exists(wal_path_)) detail::fsync_path(wal_path_);
    }

    void prepare_for_close(bool sync_wal) {
        std::unique_lock<std::shared_mutex> lock(mu_);
        closed_ = true;
        if (sync_wal && std::filesystem::exists(wal_path_)) {
            detail::fsync_path(wal_path_);
        }
    }

    void persist_meta() const {
        std::ostringstream os;
        os << "{\n"
           << "  \"formatVersion\": 1,\n"
           << "  \"engineFormat\": \"cpp-tsv-v1\",\n"
           << "  \"config\": {\n"
           << "    \"name\": \"" << detail::json_escape(config_.name) << "\",\n"
           << "    \"dimension\": " << config_.dimension << ",\n"
           << "    \"metric\": \"" << metric_to_string(config_.metric) << "\",\n"
           << "    \"index\": \"" << index_to_string(config_.index) << "\",\n"
           << "    \"normalizeVectors\": " << (config_.normalize_vectors ? "true" : "false") << ",\n"
           << "    \"hnswM\": " << config_.hnsw.m << ",\n"
           << "    \"hnswEfConstruction\": " << config_.hnsw.ef_construction << ",\n"
           << "    \"hnswEfSearch\": " << config_.hnsw.ef_search << "\n"
           << "  },\n"
           << "  \"nextSegmentId\": " << next_segment_id_ << "\n"
           << "}\n";
        detail::write_text_atomic(meta_path_, os.str());
    }

    std::vector<uint64_t> manifest_segment_ids() const {
        std::shared_lock<std::shared_mutex> lock(mu_);
        return manifest_seg_ids_;
    }

private:
    struct Entry {
        std::vector<float> vector;
        std::map<std::string, std::string> payload;
    };
    struct Location {
        bool is_sealed = false;
        uint64_t segment_id = 0;
        std::size_t row = 0;
    };
    struct SealedSegment {
        uint64_t id = 0;
        std::vector<std::string> ids;
        std::vector<float> vectors;
        std::vector<std::map<std::string, std::string>> payloads;
        std::vector<std::string> tombstones;
    };

    mutable std::shared_mutex mu_;
    std::filesystem::path root_;
    std::filesystem::path coll_dir_;
    std::filesystem::path wal_path_;
    std::filesystem::path manifest_path_;
    std::filesystem::path meta_path_;
    CollectionConfig config_;
    DurabilityLevel durability_;
    uint64_t next_segment_id_ = 1;
    std::size_t mutable_segment_max_points_ = 10000;
    uint64_t manifest_generation_ = 0;
    uint64_t manifest_wal_epoch_ = 0;
    std::vector<uint64_t> manifest_seg_ids_;
    std::vector<SealedSegment> sealed_;
    std::map<std::string, Entry> mutable_;
    std::map<std::string, Location> id_index_;
    std::set<std::string> epoch_tombstones_;
    std::vector<std::string> wal_lines_;
    std::unique_ptr<detail::HNSWIndex> hnsw_;
    bool closed_ = false;

    void ensure_open() const {
        if (closed_) throw CollkalError("closed", "Collection is closed");
    }

    bool seal_locked() {
        if (mutable_.empty() && epoch_tombstones_.empty()) return false;

        uint64_t seg_id = next_segment_id_++;
        persist_meta();

        std::ostringstream dir_ss;
        dir_ss << "seg-" << std::setw(6) << std::setfill('0') << seg_id;
        auto seg_dir = coll_dir_ / "segments" / dir_ss.str();
        std::filesystem::create_directories(seg_dir);

        std::vector<std::string> ids;
        std::vector<float> flat_vectors;
        std::vector<std::map<std::string, std::string>> payloads;
        for (const auto& [id, entry] : mutable_) {
            ids.push_back(id);
            flat_vectors.insert(flat_vectors.end(), entry.vector.begin(), entry.vector.end());
            payloads.push_back(entry.payload);
        }

        std::vector<std::string> tombstones(epoch_tombstones_.begin(), epoch_tombstones_.end());
        detail::write_segment_files(
            seg_dir,
            seg_id,
            config_.dimension,
            ids,
            flat_vectors,
            payloads,
            tombstones
        );

        manifest_seg_ids_.push_back(seg_id);
        manifest_generation_ += 1;
        manifest_wal_epoch_ += 1;
        persist_manifest();

        wal_lines_.clear();
        replace_wal_atomic(true);

        SealedSegment seg;
        seg.id = seg_id;
        seg.ids = ids;
        seg.vectors = flat_vectors;
        seg.payloads = payloads;
        seg.tombstones = std::move(tombstones);
        sealed_.push_back(std::move(seg));

        for (std::size_t r = 0; r < ids.size(); ++r) {
            id_index_[ids[r]] = Location{true, seg_id, r};
        }
        for (const auto& t : epoch_tombstones_) {
            id_index_.erase(t);
        }
        mutable_.clear();
        epoch_tombstones_.clear();
        return true;
    }

    const SealedSegment* find_sealed(uint64_t seg_id) const {
        for (const auto& seg : sealed_) {
            if (seg.id == seg_id) return &seg;
        }
        return nullptr;
    }

    const std::map<std::string, std::string>* lookup_payload(const std::string& id) const {
        auto it = id_index_.find(id);
        if (it == id_index_.end()) return nullptr;
        if (it->second.is_sealed) {
            const auto* seg = find_sealed(it->second.segment_id);
            if (!seg || it->second.row >= seg->payloads.size()) return nullptr;
            return &seg->payloads[it->second.row];
        }
        auto mit = mutable_.find(id);
        if (mit == mutable_.end()) return nullptr;
        return &mit->second.payload;
    }

    std::vector<float> lookup_vector(const std::string& id) const {
        auto it = id_index_.find(id);
        if (it == id_index_.end()) return {};
        if (it->second.is_sealed) {
            const auto* seg = find_sealed(it->second.segment_id);
            if (!seg || it->second.row >= seg->ids.size()) return {};
            const float* ptr = &seg->vectors[it->second.row * config_.dimension];
            return std::vector<float>(ptr, ptr + config_.dimension);
        }
        auto mit = mutable_.find(id);
        if (mit == mutable_.end()) return {};
        return mit->second.vector;
    }

    void rebuild_hnsw() {
        if (!hnsw_) return;
        hnsw_->clear();
        for (const auto& [id, loc] : id_index_) {
            if (loc.is_sealed) {
                const auto* seg = find_sealed(loc.segment_id);
                if (!seg || loc.row >= seg->ids.size()) continue;
                const float* ptr = &seg->vectors[loc.row * config_.dimension];
                hnsw_->upsert(id, std::vector<float>(ptr, ptr + config_.dimension));
            } else {
                auto mit = mutable_.find(id);
                if (mit != mutable_.end()) {
                    hnsw_->upsert(id, mit->second.vector);
                }
            }
        }
    }

    void persist_manifest() const {
        std::ostringstream os;
        os << "{\n"
           << "  \"formatVersion\": 1,\n"
           << "  \"generation\": " << manifest_generation_ << ",\n"
           << "  \"walEpoch\": " << manifest_wal_epoch_ << ",\n"
           << "  \"segmentIds\": [";
        for (std::size_t i = 0; i < manifest_seg_ids_.size(); ++i) {
            if (i > 0) os << ", ";
            os << manifest_seg_ids_[i];
        }
        os << "]\n}\n";
        detail::write_text_atomic(manifest_path_, os.str());
    }

    void load_sealed() {
        if (!std::filesystem::exists(manifest_path_)) return;
        std::string raw = detail::read_text(manifest_path_);
        manifest_generation_ = detail::extract_json_uint(raw, "generation", 0);
        manifest_wal_epoch_ = detail::extract_json_uint(raw, "walEpoch", 0);

        auto lb = raw.find('[');
        auto rb = raw.find(']', lb == std::string::npos ? 0 : lb);
        if (lb != std::string::npos && rb != std::string::npos) {
            std::istringstream ss(raw.substr(lb + 1, rb - lb - 1));
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                std::string trimmed;
                for (char c : tok) if (std::isdigit(static_cast<unsigned char>(c))) trimmed.push_back(c);
                if (!trimmed.empty()) manifest_seg_ids_.push_back(std::stoull(trimmed));
            }
        }

        for (uint64_t seg_id : manifest_seg_ids_) {
            std::ostringstream dir_ss;
            dir_ss << "seg-" << std::setw(6) << std::setfill('0') << seg_id;
            auto seg_dir = coll_dir_ / "segments" / dir_ss.str();
            if (std::filesystem::exists(seg_dir / "IDS.json") && !std::filesystem::exists(seg_dir / "IDS.bin")) {
                throw CollkalError(
                    "incompatibleFormat",
                    "Segment uses Python JSON format (IDS.json); refusing to open from C++ engine."
                );
            }
            auto smeta_raw = detail::read_text(seg_dir / "SEGMENT_META.json");
            uint32_t expected_crc = static_cast<uint32_t>(detail::extract_json_uint(smeta_raw, "vectorsCrc32", 0));
            std::size_t row_count = detail::extract_json_uint(smeta_raw, "rowCount", 0);

            std::ifstream ifs(seg_dir / "VECTORS.bin", std::ios::binary);
            if (!ifs) throw CollkalError("corrupted", "Missing VECTORS.bin for segment");
            std::vector<uint8_t> buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            const std::size_t data_bytes = row_count * config_.dimension * sizeof(float);
            if (buf.size() != data_bytes + 4) {
                throw CollkalError("corrupted", "VECTORS.bin size mismatch");
            }
            uint32_t trailer = static_cast<uint32_t>(buf[data_bytes]) |
                               (static_cast<uint32_t>(buf[data_bytes + 1]) << 8) |
                               (static_cast<uint32_t>(buf[data_bytes + 2]) << 16) |
                               (static_cast<uint32_t>(buf[data_bytes + 3]) << 24);
            uint32_t actual = crc32_bytes(buf.data(), data_bytes);
            if (actual != trailer || actual != expected_crc) {
                throw CollkalError("corrupted", "CRC-32 checksum mismatch on VECTORS.bin");
            }

            SealedSegment seg;
            seg.id = seg_id;
            const std::size_t float_count = row_count * config_.dimension;
            seg.vectors.resize(float_count);
            for (std::size_t i = 0; i < float_count; ++i) {
                const std::size_t off = i * 4;
                uint32_t bits = static_cast<uint32_t>(buf[off + 0]) |
                                (static_cast<uint32_t>(buf[off + 1]) << 8) |
                                (static_cast<uint32_t>(buf[off + 2]) << 16) |
                                (static_cast<uint32_t>(buf[off + 3]) << 24);
                std::memcpy(&seg.vectors[i], &bits, sizeof(float));
            }

            const std::string ids_raw = detail::read_text(seg_dir / "IDS.bin");
            if (smeta_raw.find("\"idsCrc32\"") != std::string::npos) {
                const uint32_t ids_crc = static_cast<uint32_t>(detail::extract_json_uint(smeta_raw, "idsCrc32", 0));
                if (crc32_string(ids_raw) != ids_crc) {
                    throw CollkalError("corrupted", "CRC-32 checksum mismatch on IDS.bin");
                }
            }
            std::istringstream ids_ss(ids_raw);
            std::string line;
            while (std::getline(ids_ss, line)) {
                if (!line.empty()) seg.ids.push_back(detail::unescape_field(line));
            }

            const std::string pay_raw = detail::read_text(seg_dir / "PAYLOAD.bin");
            if (smeta_raw.find("\"payloadsCrc32\"") != std::string::npos) {
                const uint32_t pay_crc = static_cast<uint32_t>(detail::extract_json_uint(smeta_raw, "payloadsCrc32", 0));
                if (crc32_string(pay_raw) != pay_crc) {
                    throw CollkalError("corrupted", "CRC-32 checksum mismatch on PAYLOAD.bin");
                }
            }
            std::istringstream pay_ss(pay_raw);
            while (std::getline(pay_ss, line)) seg.payloads.push_back(detail::decode_payload_line(line));
            while (seg.payloads.size() < seg.ids.size()) seg.payloads.emplace_back();

            const std::string tomb_raw = detail::read_text(seg_dir / "TOMBSTONES.bin");
            if (smeta_raw.find("\"tombstonesCrc32\"") != std::string::npos) {
                const uint32_t tomb_crc = static_cast<uint32_t>(detail::extract_json_uint(smeta_raw, "tombstonesCrc32", 0));
                if (crc32_string(tomb_raw) != tomb_crc) {
                    throw CollkalError("corrupted", "CRC-32 checksum mismatch on TOMBSTONES.bin");
                }
            }
            std::istringstream tomb_ss(tomb_raw);
            while (std::getline(tomb_ss, line)) {
                if (!line.empty()) seg.tombstones.push_back(detail::unescape_field(line));
            }

            for (std::size_t r = 0; r < seg.ids.size(); ++r) {
                id_index_[seg.ids[r]] = Location{true, seg_id, r};
            }
            for (const auto& t : seg.tombstones) id_index_.erase(t);
            sealed_.push_back(std::move(seg));
            if (seg_id >= next_segment_id_) next_segment_id_ = seg_id + 1;
        }
    }

    static std::string format_wal_upsert(
        const std::string& id,
        const std::vector<float>& vec,
        const std::map<std::string, std::string>& payload
    ) {
        std::ostringstream body;
        body << "U\t" << detail::escape_field(id) << "\t";
        for (std::size_t i = 0; i < vec.size(); ++i) {
            if (i > 0) body << ",";
            body << std::setprecision(9) << vec[i];
        }
        body << "\t" << detail::encode_payload_line(payload);
        uint32_t crc = crc32_string(body.str());
        return std::to_string(crc) + "|" + body.str();
    }

    static std::string format_wal_delete(const std::string& id) {
        std::string body = "D\t" + detail::escape_field(id);
        uint32_t crc = crc32_string(body);
        return std::to_string(crc) + "|" + body;
    }

    void replace_wal_atomic(bool sync) const {
        std::ostringstream os;
        for (const auto& l : wal_lines_) os << l << "\n";
        detail::write_text_atomic(wal_path_, os.str(), sync);
    }

    void replay_wal() {
        if (!std::filesystem::exists(wal_path_)) return;
        const std::string raw = detail::read_text(wal_path_);
        std::istringstream ss(raw);
        std::string line;
        std::vector<std::string> valid;
        bool truncated = false;
        std::size_t line_no = 0;

        while (std::getline(ss, line)) {
            ++line_no;
            if (line.empty()) continue;
            // Fail closed on foreign Python JSON WAL records — never truncate them!
            if (line.front() == '{') {
                throw CollkalError(
                    "incompatibleFormat",
                    "WAL uses Python JSON format; refusing to truncate or load it from the C++ engine."
                );
            }
            auto bar = line.find('|');
            if (bar == std::string::npos) {
                truncated = true;
                break;
            }
            uint32_t stored_crc = 0;
            try {
                stored_crc = static_cast<uint32_t>(std::stoul(line.substr(0, bar)));
            } catch (...) {
                truncated = true;
                break;
            }
            std::string body = line.substr(bar + 1);
            if (crc32_string(body) != stored_crc) {
                truncated = true;
                break;
            }

            std::vector<std::string> cols;
            std::istringstream bss(body);
            std::string col;
            while (std::getline(bss, col, '\t')) cols.push_back(col);
            if (cols.size() >= 3 && cols[0] == "U") {
                std::vector<float> vec;
                std::istringstream vss(cols[2]);
                std::string num;
                try {
                    while (std::getline(vss, num, ',')) {
                        if (!num.empty()) vec.push_back(std::stof(num));
                    }
                } catch (...) {
                    truncated = true;
                    break;
                }
                if (vec.size() != config_.dimension) {
                    truncated = true;
                    break;
                }
                detail::validate_finite_vec(vec, "WAL upsert");
                const std::string id = detail::unescape_field(cols[1]);
                std::map<std::string, std::string> payload =
                    cols.size() >= 4 ? detail::decode_payload_line(cols[3]) : std::map<std::string, std::string>{};
                mutable_[id] = Entry{std::move(vec), std::move(payload)};
                id_index_[id] = Location{false, 0, 0};
                epoch_tombstones_.erase(id);
                valid.push_back(line);
            } else if (cols.size() >= 2 && cols[0] == "D") {
                const std::string id = detail::unescape_field(cols[1]);
                auto it = id_index_.find(id);
                if (it != id_index_.end()) {
                    if (!it->second.is_sealed) mutable_.erase(id);
                    id_index_.erase(it);
                }
                for (const auto& seg : sealed_) {
                    if (std::find(seg.ids.begin(), seg.ids.end(), id) != seg.ids.end()) {
                        epoch_tombstones_.insert(id);
                        break;
                    }
                }
                valid.push_back(line);
            } else {
                truncated = true;
                break;
            }
        }
        (void)line_no;

        wal_lines_ = std::move(valid);
        if (truncated) replace_wal_atomic(true);
    }
};

class Database {
public:
    static std::shared_ptr<Database> open(const std::filesystem::path& path, DatabaseConfig cfg = {}) {
        std::filesystem::create_directories(path / "collections");
        auto db = std::shared_ptr<Database>(new Database(path, cfg));
        db->acquire_lock();

        try {
            auto db_meta = path / "DB_META.json";
            auto catalog = path / "CATALOG.json";
            if (std::filesystem::exists(db_meta) && std::filesystem::exists(catalog)) {
                auto meta_raw = detail::read_text(db_meta);
                auto engine_fmt = detail::extract_json_string(meta_raw, "engineFormat", "");
                if (!engine_fmt.empty() && engine_fmt != "cpp-tsv-v1") {
                    throw CollkalError(
                        "incompatibleFormat",
                        "Database uses '" + engine_fmt + "' format; refusing to open from C++ engine."
                    );
                }
                auto cat_raw = detail::read_text(catalog);
                if (cat_raw.find("\"collections\": {") != std::string::npos ||
                    cat_raw.find("\"collections\":{") != std::string::npos) {
                    throw CollkalError(
                        "incompatibleFormat",
                        "CATALOG.json uses Python object format; refusing to open from C++ engine."
                    );
                }
                db->config_.durability = durability_from_string(
                    detail::extract_json_string(meta_raw, "durability", "balanced")
                );
                for (const auto& entry : std::filesystem::directory_iterator(path / "collections")) {
                    if (!entry.is_directory()) continue;
                    auto cmeta_path = entry.path() / "COLL_META.json";
                    if (!std::filesystem::exists(cmeta_path)) continue;
                    auto cmeta = detail::read_text(cmeta_path);
                    auto c_fmt = detail::extract_json_string(cmeta, "engineFormat", "");
                    if (!c_fmt.empty() && c_fmt != "cpp-tsv-v1") {
                        throw CollkalError(
                            "incompatibleFormat",
                            "Collection uses '" + c_fmt + "' format; refusing to open from C++ engine."
                        );
                    }
                    CollectionConfig ccfg;
                    ccfg.name = detail::extract_json_string(cmeta, "name");
                    ccfg.dimension = detail::extract_json_uint(cmeta, "dimension", 1);
                    ccfg.metric = metric_from_string(detail::extract_json_string(cmeta, "metric", "cosine"));
                    ccfg.index = index_from_string(detail::extract_json_string(cmeta, "index", "flat"));
                    ccfg.normalize_vectors = detail::extract_json_bool(cmeta, "normalizeVectors", false);
                    ccfg.hnsw.m = detail::extract_json_uint(cmeta, "hnswM", 16);
                    ccfg.hnsw.ef_construction = detail::extract_json_uint(cmeta, "hnswEfConstruction", 200);
                    ccfg.hnsw.ef_search = detail::extract_json_uint(cmeta, "hnswEfSearch", 64);
                    uint64_t next_seg = detail::extract_json_uint(cmeta, "nextSegmentId", 1);
                    db->collections_[ccfg.name] = std::make_shared<Collection>(
                        path,
                        ccfg,
                        db->config_.durability,
                        next_seg,
                        db->config_.mutable_segment_max_points
                    );
                }
            } else {
                std::ostringstream dmos;
                dmos << "{\n  \"formatVersion\": 1,\n  \"engineFormat\": \"cpp-tsv-v1\",\n  \"durability\": \""
                     << durability_to_string(cfg.durability) << "\"\n}\n";
                detail::write_text_atomic(db_meta, dmos.str());
                db->persist_catalog();
            }
        } catch (...) {
            db->release_lock();
            throw;
        }
        return db;
    }

    ~Database() {
        release_lock();
    }

    std::shared_ptr<Collection> create_collection(const CollectionConfig& cfg) {
        std::lock_guard<std::mutex> lock(mu_);
        ensure_open();
        if (collections_.count(cfg.name)) {
            throw CollkalError("collectionExists", "Collection already exists: " + cfg.name);
        }
        auto coll = std::make_shared<Collection>(
            root_,
            cfg,
            config_.durability,
            1,
            config_.mutable_segment_max_points
        );
        coll->persist_meta();
        collections_[cfg.name] = coll;
        persist_catalog();
        return coll;
    }

    std::shared_ptr<Collection> collection(const std::string& name) const {
        std::lock_guard<std::mutex> lock(mu_);
        ensure_open();
        auto it = collections_.find(name);
        if (it == collections_.end()) {
            throw CollkalError("collectionNotFound", "Collection not found: " + name);
        }
        return it->second;
    }

    std::vector<std::string> list_collections() const {
        std::lock_guard<std::mutex> lock(mu_);
        ensure_open();
        std::vector<std::string> names;
        for (const auto& [k, _] : collections_) names.push_back(k);
        return names;
    }

    void checkpoint() {
        std::lock_guard<std::mutex> lock(mu_);
        ensure_open();
        for (auto& [_, coll] : collections_) coll->checkpoint();
    }

    void close() {
        std::lock_guard<std::mutex> lock(mu_);
        if (closed_) throw CollkalError("closed", "Database already closed");
        for (auto& [_, coll] : collections_) coll->prepare_for_close(true);
        closed_ = true;
        collections_.clear();
        release_lock();
    }

private:
    Database(std::filesystem::path root, DatabaseConfig cfg)
        : root_(std::move(root)), config_(cfg) {}

    void ensure_open() const {
        if (closed_) throw CollkalError("closed", "Database is closed");
    }

    void acquire_lock() {
#if defined(__unix__) || defined(__APPLE__)
        const auto lock_path = root_ / ".collkal.lock";
        int fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR, 0600);
        if (fd < 0) {
            throw CollkalError("io", "Failed to open lock file: " + lock_path.string());
        }
        if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
            ::close(fd);
            throw CollkalError("locked", "Database is already open by another writer: " + root_.string());
        }
        lock_fd_ = fd;
#endif
    }

    void release_lock() {
#if defined(__unix__) || defined(__APPLE__)
        if (lock_fd_ >= 0) {
            ::flock(lock_fd_, LOCK_UN);
            ::close(lock_fd_);
            lock_fd_ = -1;
        }
#endif
    }

    void persist_catalog() const {
        std::ostringstream os;
        os << "{\n  \"formatVersion\": 1,\n  \"engineFormat\": \"cpp-tsv-v1\",\n  \"collections\": [";
        bool first = true;
        for (const auto& [name, _] : collections_) {
            if (!first) os << ", ";
            first = false;
            os << "\"" << detail::json_escape(name) << "\"";
        }
        os << "]\n}\n";
        detail::write_text_atomic(root_ / "CATALOG.json", os.str());
    }

    mutable std::mutex mu_;
    std::filesystem::path root_;
    DatabaseConfig config_;
    std::map<std::string, std::shared_ptr<Collection>> collections_;
    int lock_fd_ = -1;
    bool closed_ = false;
};

}  // namespace collkal
