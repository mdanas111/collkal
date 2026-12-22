#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include <collkal/collkal.hpp>

namespace collkal::diag {

struct DiagnosticIssue {
    std::string severity;  // "error" | "warning"
    std::string scope;
    std::string message;
};

struct SegmentHealth {
    uint64_t segment_id = 0;
    std::size_t row_count = 0;
    std::size_t vector_bytes = 0;
    bool crc_valid = false;
};

struct DoctorReport {
    std::string root;
    bool healthy = true;
    std::size_t total_bytes = 0;
    std::size_t collection_count = 0;
    std::size_t verified_segments = 0;
    std::vector<DiagnosticIssue> issues;
};

inline std::size_t directory_size_bytes(const std::filesystem::path& dir) {
    std::size_t total = 0;
    std::error_code ec;
    if (!std::filesystem::exists(dir, ec)) return 0;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(dir, ec)) {
        if (entry.is_regular_file(ec)) {
            total += static_cast<std::size_t>(entry.file_size(ec));
        }
    }
    return total;
}

inline bool verify_vectors_bin_crc(
    const std::filesystem::path& path,
    uint32_t expected_crc,
    std::size_t expected_floats
) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    const std::size_t data_bytes = expected_floats * sizeof(float);
    if (buf.size() != data_bytes + 4) return false;
    const uint32_t trailer = static_cast<uint32_t>(buf[data_bytes]) |
                             (static_cast<uint32_t>(buf[data_bytes + 1]) << 8) |
                             (static_cast<uint32_t>(buf[data_bytes + 2]) << 16) |
                             (static_cast<uint32_t>(buf[data_bytes + 3]) << 24);
    const uint32_t actual = crc32_bytes(buf.data(), data_bytes);
    return actual == trailer && actual == expected_crc;
}

inline DoctorReport run_doctor(const std::filesystem::path& root) {
    DoctorReport report;
    report.root = root.string();
    if (!std::filesystem::exists(root)) {
        report.healthy = false;
        report.issues.push_back({"error", root.string(), "Database root does not exist"});
        return report;
    }
    report.total_bytes = directory_size_bytes(root);
    if (!std::filesystem::exists(root / "DB_META.json")) {
        report.healthy = false;
        report.issues.push_back({"error", "DB_META.json", "Missing DB_META.json"});
    }
    if (!std::filesystem::exists(root / "CATALOG.json")) {
        report.healthy = false;
        report.issues.push_back({"error", "CATALOG.json", "Missing CATALOG.json"});
    }

    const auto colls_dir = root / "collections";
    if (!std::filesystem::exists(colls_dir)) return report;

    for (const auto& entry : std::filesystem::directory_iterator(colls_dir)) {
        if (!entry.is_directory()) continue;
        report.collection_count += 1;
        const std::string cname = entry.path().filename().string();
        const auto cmeta_path = entry.path() / "COLL_META.json";
        if (!std::filesystem::exists(cmeta_path)) {
            report.healthy = false;
            report.issues.push_back({"error", cname, "Missing COLL_META.json"});
            continue;
        }
        const std::string cmeta = detail::read_text(cmeta_path);
        const std::size_t dim = detail::extract_json_uint(cmeta, "dimension", 0);

        const auto manifest_path = entry.path() / "MANIFEST.json";
        if (!std::filesystem::exists(manifest_path)) continue;
        const std::string manifest = detail::read_text(manifest_path);
        const auto lb = manifest.find('[');
        const auto rb = manifest.find(']', lb == std::string::npos ? 0 : lb);
        if (lb == std::string::npos || rb == std::string::npos) continue;

        std::istringstream ss(manifest.substr(lb + 1, rb - lb - 1));
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            std::string digits;
            for (char c : tok) {
                if (std::isdigit(static_cast<unsigned char>(c))) digits.push_back(c);
            }
            if (digits.empty()) continue;
            const uint64_t seg_id = std::stoull(digits);
            std::ostringstream dir_ss;
            dir_ss << "seg-" << std::setw(6) << std::setfill('0') << seg_id;
            const auto seg_dir = entry.path() / "segments" / dir_ss.str();
            const auto smeta_path = seg_dir / "SEGMENT_META.json";
            if (!std::filesystem::exists(smeta_path)) {
                report.healthy = false;
                report.issues.push_back({"error", cname + "/" + dir_ss.str(), "Missing SEGMENT_META.json"});
                continue;
            }
            const std::string smeta = detail::read_text(smeta_path);
            const std::size_t row_count = detail::extract_json_uint(smeta, "rowCount", 0);
            const uint32_t expected_crc = static_cast<uint32_t>(detail::extract_json_uint(smeta, "vectorsCrc32", 0));
            if (!verify_vectors_bin_crc(seg_dir / "VECTORS.bin", expected_crc, row_count * dim)) {
                report.healthy = false;
                report.issues.push_back({"error", cname + "/" + dir_ss.str(), "VECTORS.bin CRC-32 mismatch"});
            } else {
                report.verified_segments += 1;
            }
        }
    }
    return report;
}

inline std::string export_collection_json(const Collection& coll) {
    std::ostringstream os;
    os << "{\n"
       << "  \"format\": \"collkal-snapshot-v1\",\n"
       << "  \"config\": {\n"
       << "    \"name\": \"" << detail::json_escape(coll.config().name) << "\",\n"
       << "    \"dimension\": " << coll.config().dimension << ",\n"
       << "    \"metric\": \"" << metric_to_string(coll.config().metric) << "\",\n"
       << "    \"index\": \"" << index_to_string(coll.config().index) << "\",\n"
       << "    \"normalizeVectors\": " << (coll.config().normalize_vectors ? "true" : "false") << "\n"
       << "  },\n"
       << "  \"pointCount\": " << coll.count() << "\n"
       << "}\n";
    return os.str();
}

}  // namespace collkal::diag
