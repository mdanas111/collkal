#include <collkal/collkal.hpp>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

namespace {
void require(bool condition, const std::string& message, int line) {
    if (!condition) {
        std::cerr << "Test failure at line " << line << ": " << message << "\n";
        std::exit(1);
    }
}
}  // namespace

#define REQUIRE(cond) require((cond), #cond, __LINE__)

int main() {
    // 1. IEEE CRC-32 check vector "123456789" -> 0xCBF43926
    REQUIRE(collkal::crc32_string("123456789") == 0xCBF43926u);

    auto root = std::filesystem::temp_directory_path() / "Collkal-Cpp-Tests";
    std::filesystem::remove_all(root);

    // 2. Open, create collection, upsert, search, seal, reopen
    {
        auto db = collkal::Database::open(root, collkal::DatabaseConfig{collkal::DurabilityLevel::Strict});
        auto coll = db->create_collection({"docs", 3, collkal::DistanceMetric::Cosine, collkal::IndexConfig::Flat, true});
        coll->upsert({
            {"a", {1.0f, 0.0f, 0.0f}, {{"title", "Alpha"}}},
            {"b", {0.0f, 1.0f, 0.0f}, {{"title", "Beta"}}},
        });
        auto hits = coll->search({{1.0f, 0.0f, 0.0f}, 2, true, false});
        REQUIRE(hits.size() == 2);
        REQUIRE(hits[0].id == "a");
        REQUIRE(std::fabs(hits[0].distance) < 1e-5f);
        REQUIRE(coll->seal());
        db->close();
    }

    // 3. Reopen verifies VECTORS.bin CRC-32 and restores points
    {
        auto db = collkal::Database::open(root);
        auto coll = db->collection("docs");
        REQUIRE(coll->count() == 2);
        coll->remove({"b"});
        REQUIRE(coll->count() == 1);
        db->close();
    }

    // 4. Reopen again replays WAL delete
    {
        auto db = collkal::Database::open(root);
        auto coll = db->collection("docs");
        REQUIRE(coll->count() == 1);
        coll->upsert({
            {"c", {0.9f, 0.1f, 0.0f}, {{"category", "guide"}, {"priority", "10"}, {"title", "Compaction Notes"}}},
            {"d", {0.8f, 0.2f, 0.0f}, {{"category", "notes"}, {"priority", "2"}, {"title", "WAL Overview"}}},
        });
        REQUIRE(coll->seal());

        // Metadata filtering (AND + Eq/Gte/Contains/In)
        collkal::MetadataFilter f_and;
        f_and.combinator = collkal::FilterCombinator::And;
        f_and.conditions = {
            {"category", collkal::FilterOperator::Eq, "guide", {}},
            {"priority", collkal::FilterOperator::Gte, "5", {}},
            {"title", collkal::FilterOperator::Contains, "compact", {}},
        };
        auto fhits = coll->search({{1.0f, 0.0f, 0.0f}, 5, true, false, std::nullopt, f_and});
        REQUIRE(fhits.size() == 1);
        REQUIRE(fhits[0].id == "c");

        collkal::MetadataFilter f_or;
        f_or.combinator = collkal::FilterCombinator::Or;
        f_or.conditions = {
            {"category", collkal::FilterOperator::In, "", {"guide", "notes"}},
        };
        auto ohits = coll->search({{1.0f, 0.0f, 0.0f}, 5, true, false, std::nullopt, f_or});
        REQUIRE(ohits.size() == 2);

        // Segment compaction merges segments & drops tombstones
        auto report = coll->compact();
        REQUIRE(report.compacted);
        REQUIRE(report.removed_segments >= 2);
        REQUIRE(report.tombstones_dropped >= 1);
        REQUIRE(report.live_points == 3);
        REQUIRE(coll->manifest_segment_ids().size() == 1);
        db->close();
    }

    // 5. Reopen compacted flat collection and verify CRC-32 + HNSW collection parity
    {
        auto db = collkal::Database::open(root);
        auto docs = db->collection("docs");
        REQUIRE(docs->count() == 3);

        collkal::CollectionConfig hcfg;
        hcfg.name = "hnsw-docs";
        hcfg.dimension = 3;
        hcfg.metric = collkal::DistanceMetric::Cosine;
        hcfg.index = collkal::IndexConfig::HNSW;
        hcfg.normalize_vectors = true;
        hcfg.hnsw = {8, 64, 32};

        auto hcoll = db->create_collection(hcfg);
        hcoll->upsert({
            {"h1", {1.0f, 0.0f, 0.0f}, {{"tag", "core"}}},
            {"h2", {0.95f, 0.05f, 0.0f}, {{"tag", "search"}}},
            {"h3", {0.0f, 1.0f, 0.0f}, {{"tag", "core"}}},
            {"h4", {0.0f, 0.0f, 1.0f}, {{"tag", "storage"}}},
        });
        auto hhits = hcoll->search({{1.0f, 0.0f, 0.0f}, 2, true, true, 32});
        REQUIRE(hhits.size() == 2);
        REQUIRE(hhits[0].id == "h1");
        REQUIRE(hhits[0].vector.size() == 3);

        // Filtered HNSW search
        collkal::MetadataFilter hf;
        hf.conditions = {{"tag", collkal::FilterOperator::Eq, "storage", {}}};
        auto hfhits = hcoll->search({{1.0f, 0.0f, 0.0f}, 1, true, false, std::nullopt, hf});
        REQUIRE(hfhits.size() == 1);
        REQUIRE(hfhits[0].id == "h4");

        REQUIRE(hcoll->seal());
        auto clean_report = hcoll->compact();
        REQUIRE(!clean_report.compacted);
        REQUIRE(clean_report.live_points == 4);

        hcoll->remove({"h1"});
        REQUIRE(hcoll->count() == 3);
        auto hreport = hcoll->compact();
        REQUIRE(hreport.compacted);
        REQUIRE(hreport.tombstones_dropped >= 1);
        REQUIRE(hreport.live_points == 3);
        db->close();
    }

    // 6. Reopen persists IndexConfig::HNSW and serves accurate results
    {
        auto db = collkal::Database::open(root);
        auto hcoll = db->collection("hnsw-docs");
        REQUIRE(hcoll->config().index == collkal::IndexConfig::HNSW);
        REQUIRE(hcoll->count() == 3);
        auto hhits = hcoll->search({{1.0f, 0.0f, 0.0f}, 1, true, false});
        REQUIRE(hhits.size() == 1);
        REQUIRE(hhits[0].id == "h2");
        db->close();
    }

    std::filesystem::remove_all(root);
    std::cout << "All Collkal C++20 unit tests passed.\n";
    return 0;
}
