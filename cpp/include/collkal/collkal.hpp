#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream> 
#include <iomanip>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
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

struct SearchRequest {
    std::vector<float> vector;
    std::size_t k = 5;
    bool with_payload = false;
    bool with_vector = false;
};

struct CollectionConfig {
    std::string name;
    std::size_t dimension = 0;
    DistanceMetric metric = DistanceMetric::Cosine;
    IndexConfig index = IndexConfig::Flat;
    bool normalize_vectors = false;
};

struct DatabaseConfig {
    DurabilityLevel durability = DurabilityLevel::Balanced;
    std::size_t mutable_segment_max_points = 10000;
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

inline void fsync_path(const std::filesystem::path& p) {
#if defined(__unix__) || defined(__APPLE__)
    int fd = ::open(p.c_str(), O_RDONLY);
    if (fd >= 0) {
        ::fsync(fd);
        ::close(fd);
    }
#else
    (void)p;
#endif
}

inline void write_text_atomic(const std::filesystem::path& target, const std::string& content, bool sync = true) {
    std::filesystem::create_directories(target.parent_path());
    auto tmp = target;
    tmp += ".tmp";
    {
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) throw CollkalError("io", "Failed to open temp file for write: " + tmp.string());
        ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
        ofs.flush();
    }
    if (sync) fsync_path(tmp);
    std::filesystem::rename(tmp, target);
}

inline std::string read_text(const std::filesystem::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) throw CollkalError("io", "Failed to read file: " + p.string());
    std::ostringstream ss;
    ss << ifs.rdbuf();
    return ss.str();
}

inline std::vector<float> normalize_vec(const std::vector<float>& v) {
    double sum_sq = 0.0;
    for (float x : v) sum_sq += static_cast<double>(x) * static_cast<double>(x);
    double norm = std::sqrt(sum_sq);
    if (norm == 0.0) {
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
        os << json_escape(k) << "=" << json_escape(v);
    }
    return os.str();
}

inline std::map<std::string, std::string> decode_payload_line(const std::string& raw) {
    std::map<std::string, std::string> out;
    if (raw.empty()) return out;
    std::istringstream ss(raw);
    std::string item;
    while (std::getline(ss, item, ';')) {
        auto eq = item.find('=');
        if (eq != std::string::npos) {
            out[item.substr(0, eq)] = item.substr(eq + 1);
        }
    }
    return out;
}

}  // namespace detail

class Collection {
public:
    Collection(
        std::filesystem::path root,
        CollectionConfig cfg,
        DurabilityLevel durability,
        uint64_t next_segment_id = 1
    ) : root_(std::move(root)),
        config_(std::move(cfg)),
        durability_(durability),
        next_segment_id_(next_segment_id) {
        if (!detail::is_safe_name(config_.name)) {
            throw CollkalError("invalidArgument", "Invalid collection name: " + config_.name);
        }
        if (config_.dimension == 0) {
            throw CollkalError("invalidArgument", "Collection dimension must be >= 1");
        }
        if (config_.index != IndexConfig::Flat) {
            throw CollkalError("invalidArgument", "Only 'flat' index is supported in core C++ engine");
        }
        coll_dir_ = root_ / "collections" / config_.name;
        wal_path_ = coll_dir_ / "wal" / "wal.log";
        manifest_path_ = coll_dir_ / "MANIFEST.json";
        meta_path_ = coll_dir_ / "COLL_META.json";

        load_sealed();
        replay_wal();
    }

    const CollectionConfig& config() const { return config_; }
    const std::string& name() const { return config_.name; }

    void upsert(const std::vector<Point>& points) {
        ensure_open();
        for (const auto& pt : points) {
            if (pt.id.empty() || pt.id.size() > 512) {
                throw CollkalError("invalidPointID", "Invalid point ID");
            }
            if (pt.vector.size() != config_.dimension) {
                throw CollkalError("invalidDimension", "Vector dimension mismatch for " + pt.id);
            }
            std::vector<float> vec = config_.normalize_vectors ? detail::normalize_vec(pt.vector) : pt.vector;
            mutable_[pt.id] = Entry{vec, pt.payload};
            id_index_[pt.id] = Location{false, 0, 0};
            epoch_tombstones_.erase(pt.id);
            append_wal_upsert(pt.id, vec, pt.payload);
        }
        flush_wal(durability_ == DurabilityLevel::Strict);
    }

    void remove(const std::vector<std::string>& ids) {
        ensure_open();
        for (const auto& id : ids) {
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
            append_wal_delete(id);
        }
        flush_wal(durability_ == DurabilityLevel::Strict);
    }

    std::size_t count() const { return id_index_.size(); }

    std::vector<ScoredPoint> search(const SearchRequest& req) const {
        if (req.vector.size() != config_.dimension) {
            throw CollkalError("invalidDimension", "Query dimension mismatch");
        }
        if (req.k == 0) {
            throw CollkalError("invalidArgument", "k must be >= 1");
        }
        if (id_index_.empty()) return {};

        std::vector<float> query = config_.normalize_vectors ? detail::normalize_vec(req.vector) : req.vector;
        std::vector<ScoredPoint> candidates;
        candidates.reserve(id_index_.size());

        for (const auto& seg : sealed_) {
            for (std::size_t row = 0; row < seg.ids.size(); ++row) {
                const auto& id = seg.ids[row];
                auto it = id_index_.find(id);
                if (it == id_index_.end() || !it->second.is_sealed ||
                    it->second.segment_id != seg.id || it->second.row != row) {
                    continue;
                }
                const float* row_ptr = &seg.vectors[row * config_.dimension];
                float dist = detail::compute_distance(query, row_ptr, config_.dimension, config_.metric);
                ScoredPoint sp;
                sp.id = id;
                sp.distance = dist;
                sp.source = "seg-" + std::to_string(seg.id);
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
        ensure_open();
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

        // Write VECTORS.bin (Float32LE) with 4-byte IEEE CRC-32 trailer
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
        uint32_t vec_crc = crc32_bytes(buf.data(), raw_bytes);
        buf[raw_bytes + 0] = static_cast<uint8_t>(vec_crc & 0xFF);
        buf[raw_bytes + 1] = static_cast<uint8_t>((vec_crc >> 8) & 0xFF);
        buf[raw_bytes + 2] = static_cast<uint8_t>((vec_crc >> 16) & 0xFF);
        buf[raw_bytes + 3] = static_cast<uint8_t>((vec_crc >> 24) & 0xFF);

        {
            auto tmp = seg_dir / "VECTORS.bin.tmp";
            std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
            ofs.flush();
            detail::fsync_path(tmp);
            std::filesystem::rename(tmp, seg_dir / "VECTORS.bin");
        }

        std::ostringstream ids_os, pay_os, tomb_os;
        for (const auto& id : ids) ids_os << id << "\n";
        for (const auto& p : payloads) pay_os << detail::encode_payload_line(p) << "\n";
        for (const auto& t : epoch_tombstones_) tomb_os << t << "\n";

        detail::write_text_atomic(seg_dir / "IDS.bin", ids_os.str());
        detail::write_text_atomic(seg_dir / "PAYLOAD.bin", pay_os.str());
        detail::write_text_atomic(seg_dir / "TOMBSTONES.bin", tomb_os.str());

        std::ostringstream smeta;
        smeta << "{\n"
              << "  \"formatVersion\": 1,\n"
              << "  \"segmentId\": " << seg_id << ",\n"
              << "  \"dimension\": " << config_.dimension << ",\n"
              << "  \"rowCount\": " << ids.size() << ",\n"
              << "  \"vectorsCrc32\": " << vec_crc << "\n"
              << "}\n";
        detail::write_text_atomic(seg_dir / "SEGMENT_META.json", smeta.str());

        manifest_seg_ids_.push_back(seg_id);
        manifest_generation_ += 1;
        manifest_wal_epoch_ += 1;
        persist_manifest();

        wal_lines_.clear();
        flush_wal(true);

        SealedSegment seg;
        seg.id = seg_id;
        seg.ids = ids;
        seg.vectors = flat_vectors;
        seg.payloads = payloads;
        seg.tombstones.assign(epoch_tombstones_.begin(), epoch_tombstones_.end());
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

    void checkpoint() {
        ensure_open();
        if (!mutable_.empty() || !epoch_tombstones_.empty()) {
            seal();
            return;
        }
        flush_wal(true);
    }

    void prepare_for_close(bool sync_wal) {
        closed_ = true;
        if (sync_wal) flush_wal(true);
    }

    void persist_meta() const {
        std::ostringstream os;
        os << "{\n"
           << "  \"formatVersion\": 1,\n"
           << "  \"config\": {\n"
           << "    \"name\": \"" << detail::json_escape(config_.name) << "\",\n"
           << "    \"dimension\": " << config_.dimension << ",\n"
           << "    \"metric\": \"" << metric_to_string(config_.metric) << "\",\n"
           << "    \"index\": \"flat\",\n"
           << "    \"normalizeVectors\": " << (config_.normalize_vectors ? "true" : "false") << "\n"
           << "  },\n"
           << "  \"nextSegmentId\": " << next_segment_id_ << "\n"
           << "}\n";
        detail::write_text_atomic(meta_path_, os.str());
    }

    std::vector<uint64_t> manifest_segment_ids() const { return manifest_seg_ids_; }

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

    std::filesystem::path root_;
    std::filesystem::path coll_dir_;
    std::filesystem::path wal_path_;
    std::filesystem::path manifest_path_;
    std::filesystem::path meta_path_;
    CollectionConfig config_;
    DurabilityLevel durability_;
    uint64_t next_segment_id_ = 1;
    uint64_t manifest_generation_ = 0;
    uint64_t manifest_wal_epoch_ = 0;
    std::vector<uint64_t> manifest_seg_ids_;
    std::vector<SealedSegment> sealed_;
    std::map<std::string, Entry> mutable_;
    std::map<std::string, Location> id_index_;
    std::set<std::string> epoch_tombstones_;
    std::vector<std::string> wal_lines_;
    bool closed_ = false;

    void ensure_open() const {
        if (closed_) throw CollkalError("closed", "Collection is closed");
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
            seg.vectors.resize(row_count * config_.dimension);
            if (data_bytes > 0) {
                std::copy_n(buf.data(), data_bytes, reinterpret_cast<uint8_t*>(seg.vectors.data()));
            }

            std::istringstream ids_ss(detail::read_text(seg_dir / "IDS.bin"));
            std::string line;
            while (std::getline(ids_ss, line)) if (!line.empty()) seg.ids.push_back(line);

            std::istringstream pay_ss(detail::read_text(seg_dir / "PAYLOAD.bin"));
            while (std::getline(pay_ss, line)) seg.payloads.push_back(detail::decode_payload_line(line));
            while (seg.payloads.size() < seg.ids.size()) seg.payloads.emplace_back();

            std::istringstream tomb_ss(detail::read_text(seg_dir / "TOMBSTONES.bin"));
            while (std::getline(tomb_ss, line)) if (!line.empty()) seg.tombstones.push_back(line);

            for (std::size_t r = 0; r < seg.ids.size(); ++r) {
                id_index_[seg.ids[r]] = Location{true, seg_id, r};
            }
            for (const auto& t : seg.tombstones) id_index_.erase(t);
            sealed_.push_back(std::move(seg));
            if (seg_id >= next_segment_id_) next_segment_id_ = seg_id + 1;
        }
    }

    void append_wal_upsert(const std::string& id, const std::vector<float>& vec, const std::map<std::string, std::string>& payload) {
        std::ostringstream body;
        body << "U\t" << detail::json_escape(id) << "\t";
        for (std::size_t i = 0; i < vec.size(); ++i) {
            if (i > 0) body << ",";
            body << std::setprecision(9) << vec[i];
        }
        body << "\t" << detail::encode_payload_line(payload);
        uint32_t crc = crc32_string(body.str());
        wal_lines_.push_back(std::to_string(crc) + "|" + body.str());
    }

    void append_wal_delete(const std::string& id) {
        std::string body = "D\t" + detail::json_escape(id);
        uint32_t crc = crc32_string(body);
        wal_lines_.push_back(std::to_string(crc) + "|" + body);
    }

    void flush_wal(bool sync) const {
        std::ostringstream os;
        for (const auto& l : wal_lines_) os << l << "\n";
        detail::write_text_atomic(wal_path_, os.str(), sync);
    }

    void replay_wal() {
        if (!std::filesystem::exists(wal_path_)) return;
        std::istringstream ss(detail::read_text(wal_path_));
        std::string line;
        std::vector<std::string> valid;
        bool truncated = false;

        while (std::getline(ss, line)) {
            if (line.empty()) continue;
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
                while (std::getline(vss, num, ',')) {
                    if (!num.empty()) vec.push_back(std::stof(num));
                }
                if (vec.size() != config_.dimension) {
                    truncated = true;
                    break;
                }
                std::map<std::string, std::string> payload =
                    cols.size() >= 4 ? detail::decode_payload_line(cols[3]) : std::map<std::string, std::string>{};
                mutable_[cols[1]] = Entry{std::move(vec), std::move(payload)};
                id_index_[cols[1]] = Location{false, 0, 0};
                epoch_tombstones_.erase(cols[1]);
                valid.push_back(line);
            } else if (cols.size() >= 2 && cols[0] == "D") {
                auto it = id_index_.find(cols[1]);
                if (it != id_index_.end()) {
                    if (!it->second.is_sealed) mutable_.erase(cols[1]);
                    id_index_.erase(it);
                }
                valid.push_back(line);
            } else {
                truncated = true;
                break;
            }
        }

        wal_lines_ = std::move(valid);
        if (truncated) flush_wal(true);
    }
};

class Database {
public:
    static std::shared_ptr<Database> open(const std::filesystem::path& path, DatabaseConfig cfg = {}) {
        std::filesystem::create_directories(path / "collections");
        auto db_meta = path / "DB_META.json";
        auto catalog = path / "CATALOG.json";
        auto db = std::shared_ptr<Database>(new Database(path, cfg));

        if (std::filesystem::exists(db_meta) && std::filesystem::exists(catalog)) {
            auto meta_raw = detail::read_text(db_meta);
            db->config_.durability = durability_from_string(
                detail::extract_json_string(meta_raw, "durability", "balanced")
            );
            for (const auto& entry : std::filesystem::directory_iterator(path / "collections")) {
                if (!entry.is_directory()) continue;
                auto cmeta_path = entry.path() / "COLL_META.json";
                if (!std::filesystem::exists(cmeta_path)) continue;
                auto cmeta = detail::read_text(cmeta_path);
                CollectionConfig ccfg;
                ccfg.name = detail::extract_json_string(cmeta, "name");
                ccfg.dimension = detail::extract_json_uint(cmeta, "dimension", 1);
                ccfg.metric = metric_from_string(detail::extract_json_string(cmeta, "metric", "cosine"));
                ccfg.normalize_vectors = detail::extract_json_bool(cmeta, "normalizeVectors", false);
                uint64_t next_seg = detail::extract_json_uint(cmeta, "nextSegmentId", 1);
                db->collections_[ccfg.name] = std::make_shared<Collection>(path, ccfg, db->config_.durability, next_seg);
            }
        } else {
            std::ostringstream dmos;
            dmos << "{\n  \"formatVersion\": 1,\n  \"durability\": \""
                 << durability_to_string(cfg.durability) << "\"\n}\n";
            detail::write_text_atomic(db_meta, dmos.str());
            db->persist_catalog();
        }
        return db;
    }

    std::shared_ptr<Collection> create_collection(const CollectionConfig& cfg) {
        ensure_open();
        if (collections_.count(cfg.name)) {
            throw CollkalError("collectionExists", "Collection already exists: " + cfg.name);
        }
        auto coll = std::make_shared<Collection>(root_, cfg, config_.durability, 1);
        coll->persist_meta();
        collections_[cfg.name] = coll;
        persist_catalog();
        return coll;
    }

    std::shared_ptr<Collection> collection(const std::string& name) const {
        ensure_open();
        auto it = collections_.find(name);
        if (it == collections_.end()) {
            throw CollkalError("collectionNotFound", "Collection not found: " + name);
        }
        return it->second;
    }

    std::vector<std::string> list_collections() const {
        ensure_open();
        std::vector<std::string> names;
        for (const auto& [k, _] : collections_) names.push_back(k);
        return names;
    }

    void checkpoint() {
        ensure_open();
        for (auto& [_, coll] : collections_) coll->checkpoint();
    }

    void close() {
        if (closed_) throw CollkalError("closed", "Database already closed");
        for (auto& [_, coll] : collections_) coll->prepare_for_close(true);
        closed_ = true;
        collections_.clear();
    }

private:
    Database(std::filesystem::path root, DatabaseConfig cfg)
        : root_(std::move(root)), config_(cfg) {}

    void ensure_open() const {
        if (closed_) throw CollkalError("closed", "Database is closed");
    }

    void persist_catalog() const {
        std::ostringstream os;
        os << "{\n  \"formatVersion\": 1,\n  \"collections\": [";
        bool first = true;
        for (const auto& [name, _] : collections_) {
            if (!first) os << ", ";
            first = false;
            os << "\"" << detail::json_escape(name) << "\"";
        }
        os << "]\n}\n";
        detail::write_text_atomic(root_ / "CATALOG.json", os.str());
    }

    std::filesystem::path root_;
    DatabaseConfig config_;
    std::map<std::string, std::shared_ptr<Collection>> collections_;
    bool closed_ = false;
};

}  // namespace collkal
