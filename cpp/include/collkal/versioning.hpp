#pragma once

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "collkal/formats.hpp"

namespace collkal::versioning {

struct VersionDiff {
    std::string from_version;
    std::string to_version;
    std::vector<std::string> added;
    std::vector<std::string> updated;
    std::vector<std::string> deleted;

    bool is_empty() const noexcept {
        return added.empty() && updated.empty() && deleted.empty();
    }

    std::size_t total_changes() const noexcept {
        return added.size() + updated.size() + deleted.size();
    }
};

struct VersionCommit {
    std::string version_id;
    std::string parent_id;
    std::string message;
    std::unordered_map<std::string, std::uint32_t> point_crcs;
    std::vector<std::string> tags;
};

struct RollbackPlan {
    std::string from_version;
    std::string to_version;
    std::vector<std::string> restore_ids;
    std::vector<std::string> delete_ids;
};

inline std::uint32_t digest_point(
    const std::string& id,
    const std::vector<float>& vector,
    const std::string& metadata_json) {
    std::vector<std::uint8_t> buf;
    buf.reserve(id.size() + vector.size() * 4 + metadata_json.size() + 2);
    for (char ch : id) buf.push_back(static_cast<std::uint8_t>(ch));
    buf.push_back(0);
    for (float v : vector) formats::append_f32_le(buf, v);
    for (char ch : metadata_json) buf.push_back(static_cast<std::uint8_t>(ch));
    return formats::crc32_ieee(buf.data(), buf.size());
}

class VersionHistory {
public:
    explicit VersionHistory(std::string collection_name)
        : collection_name_(std::move(collection_name)) {}

    const std::string& head() const noexcept { return head_; }
    const std::string& collection_name() const noexcept { return collection_name_; }

    const VersionCommit& commit(
        const std::unordered_map<std::string, std::uint32_t>& point_crcs,
        const std::string& message = "",
        const std::string& tag = "") {
        ++seq_;
        std::ostringstream id_oss;
        id_oss << 'v' << std::setw(4) << std::setfill('0') << seq_;
        const std::string vid = id_oss.str();

        VersionCommit entry;
        entry.version_id = vid;
        entry.parent_id = head_;
        entry.message = message;
        entry.point_crcs = point_crcs;
        if (!tag.empty()) {
            entry.tags.push_back(tag);
            tags_[tag] = vid;
        }
        auto [it, _] = commits_.emplace(vid, std::move(entry));
        head_ = vid;
        return it->second;
    }

    const VersionCommit& resolve(const std::string& ref) const {
        if (auto it = commits_.find(ref); it != commits_.end()) {
            return it->second;
        }
        if (auto tit = tags_.find(ref); tit != tags_.end()) {
            return commits_.at(tit->second);
        }
        throw std::invalid_argument("Unknown version or tag");
    }

    VersionDiff diff(const std::string& from_ref, const std::string& to_ref) const {
        const auto& a = resolve(from_ref);
        const auto& b = resolve(to_ref);
        VersionDiff d;
        d.from_version = a.version_id;
        d.to_version = b.version_id;
        for (const auto& [id, crc] : b.point_crcs) {
            auto ait = a.point_crcs.find(id);
            if (ait == a.point_crcs.end()) {
                d.added.push_back(id);
            } else if (ait->second != crc) {
                d.updated.push_back(id);
            }
        }
        for (const auto& [id, _] : a.point_crcs) {
            if (b.point_crcs.count(id) == 0) {
                d.deleted.push_back(id);
            }
        }
        std::sort(d.added.begin(), d.added.end());
        std::sort(d.updated.begin(), d.updated.end());
        std::sort(d.deleted.begin(), d.deleted.end());
        return d;
    }

    RollbackPlan rollback_plan(const std::string& target_ref) const {
        if (head_.empty()) {
            throw std::runtime_error("No commits exist");
        }
        const auto d = diff(head_, target_ref);
        RollbackPlan plan;
        plan.from_version = d.from_version;
        plan.to_version = d.to_version;
        plan.restore_ids = d.added;
        plan.restore_ids.insert(plan.restore_ids.end(), d.updated.begin(), d.updated.end());
        std::sort(plan.restore_ids.begin(), plan.restore_ids.end());
        plan.delete_ids = d.deleted;
        return plan;
    }

    std::vector<std::string> lineage() const {
        std::vector<std::string> chain;
        std::unordered_set<std::string> seen;
        std::string cur = head_;
        while (!cur.empty() && seen.insert(cur).second) {
            auto it = commits_.find(cur);
            if (it == commits_.end()) break;
            chain.push_back(cur);
            cur = it->second.parent_id;
        }
        return chain;
    }

private:
    std::string collection_name_;
    std::unordered_map<std::string, VersionCommit> commits_;
    std::unordered_map<std::string, std::string> tags_;
    std::string head_;
    std::uint64_t seq_ = 0;
};

}  // namespace collkal::versioning
