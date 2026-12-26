#include <collkal/collkal.hpp>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <unordered_set>

namespace {
void require(bool condition, const std::string& message, int line) {
    if (!condition) {
        std::cerr << "Test failure at line " << line << ": " << message << "\n";
        std::exit(1);
    }
}

template <typename Fn>
bool throws_code(Fn&& fn, const std::string& expected_code) {
    try {
        fn();
        return false;
    } catch (const collkal::CollkalError& e) {
        return e.code == expected_code;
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

    // 7. Regression H5: NaN / Inf rejected on upsert and search
    {
        auto db = collkal::Database::open(root);
        auto coll = db->create_collection({"finite", 3, collkal::DistanceMetric::L2, collkal::IndexConfig::Flat, false});
        float nan_v = std::numeric_limits<float>::quiet_NaN();
        float inf_v = std::numeric_limits<float>::infinity();
        REQUIRE(throws_code([&] { coll->upsert({{"bad1", {nan_v, 0.0f, 0.0f}, {}}}); }, "invalidArgument"));
        REQUIRE(throws_code([&] { coll->upsert({{"bad2", {0.0f, inf_v, 0.0f}, {}}}); }, "invalidArgument"));
        coll->upsert({{"ok", {1.0f, 0.0f, 0.0f}, {}}});
        REQUIRE(throws_code([&] { coll->search({{nan_v, 0.0f, 0.0f}, 1, false, false}); }, "invalidArgument"));
        REQUIRE(throws_code([&] { coll->search({{0.0f, -inf_v, 0.0f}, 1, false, false}); }, "invalidArgument"));
        db->close();
    }
    std::filesystem::remove_all(root);

    // 8. Regression H2: IDs & payload values with newlines, tabs, semicolons, equals, backslashes round-trip
    {
        const std::string special_id = "id\nwith\r\nlines\t;key=val\\end";
        const std::string special_val = "line1\nline2\t;a=b\\c";
        {
            auto db = collkal::Database::open(root);
            auto coll = db->create_collection({"escape", 3, collkal::DistanceMetric::L2, collkal::IndexConfig::Flat, false});
            coll->upsert({
                {special_id, {1.0f, 2.0f, 3.0f}, {{"note", special_val}, {"k;1", "v=2"}}},
                {"plain", {9.0f, 9.0f, 9.0f}, {{"note", "ok"}}},
            });
            db->close();
        }
        // Reopen from WAL
        {
            auto db = collkal::Database::open(root);
            auto coll = db->collection("escape");
            REQUIRE(coll->count() == 2);
            auto hits = coll->search({{1.0f, 2.0f, 3.0f}, 1, true, false});
            REQUIRE(hits.size() == 1);
            REQUIRE(hits[0].id == special_id);
            REQUIRE(hits[0].payload.at("note") == special_val);
            REQUIRE(hits[0].payload.at("k;1") == "v=2");
            REQUIRE(coll->seal());
            db->close();
        }
        // Reopen from sealed segment
        {
            auto db = collkal::Database::open(root);
            auto coll = db->collection("escape");
            REQUIRE(coll->count() == 2);
            auto hits = coll->search({{1.0f, 2.0f, 3.0f}, 1, true, false});
            REQUIRE(hits.size() == 1);
            REQUIRE(hits[0].id == special_id);
            REQUIRE(hits[0].payload.at("note") == special_val);
            coll->remove({special_id});
            REQUIRE(coll->count() == 1);
            REQUIRE(coll->seal());
            db->close();
        }
        // Reopen after tombstone delete
        {
            auto db = collkal::Database::open(root);
            auto coll = db->collection("escape");
            REQUIRE(coll->count() == 1);
            auto hits = coll->search({{1.0f, 2.0f, 3.0f}, 1, true, false});
            REQUIRE(hits[0].id == "plain");
            db->close();
        }
    }
    std::filesystem::remove_all(root);

    // 9. Regression H4: Exclusive advisory writer lock prevents second open until close()
    {
        auto db1 = collkal::Database::open(root);
        REQUIRE(throws_code([&] { (void)collkal::Database::open(root); }, "locked"));
        db1->close();
        auto db2 = collkal::Database::open(root);
        db2->close();
    }
    std::filesystem::remove_all(root);

    // 10. Regression C2: Refuse Python JSON database format without modifying files
    {
        std::filesystem::create_directories(root / "collections" / "pycoll" / "wal");
        const std::string py_db_meta = R"({"engineFormat":"python-json-v1","config":{"durability":"strict"}})";
        const std::string py_catalog = R"({"collections":{"pycoll":{"name":"pycoll"}}})";
        const std::string py_wal = "{\"op\":\"upsert\",\"id\":\"x\",\"vector\":[1,0],\"crc32\":1}\n";
        collkal::detail::write_text_atomic(root / "DB_META.json", py_db_meta);
        collkal::detail::write_text_atomic(root / "CATALOG.json", py_catalog);
        collkal::detail::write_text_atomic(root / "collections" / "pycoll" / "wal" / "wal.log", py_wal);

        REQUIRE(throws_code([&] { (void)collkal::Database::open(root); }, "incompatibleFormat"));
        REQUIRE(collkal::detail::read_text(root / "DB_META.json") == py_db_meta);
        REQUIRE(collkal::detail::read_text(root / "CATALOG.json") == py_catalog);
        REQUIRE(collkal::detail::read_text(root / "collections" / "pycoll" / "wal" / "wal.log") == py_wal);
    }
    std::filesystem::remove_all(root);

    // 11. Regression C3: write_text_atomic failure leaves existing target untouched and cleans temp file
    {
        std::filesystem::create_directories(root);
        auto target = root / "state.json";
        collkal::detail::write_text_atomic(target, "original");
        // Placing a directory at target.tmp forces temp-file open failure even as root
        std::filesystem::create_directory(root / "state.json.tmp");
        REQUIRE(throws_code([&] { collkal::detail::write_text_atomic(target, "boom"); }, "io"));
        REQUIRE(collkal::detail::read_text(target) == "original");
        std::filesystem::remove_all(root / "state.json.tmp");
    }
    std::filesystem::remove_all(root);

    // 12. Regression H1: HNSW Recall@10 >= 0.90 on clustered 32d vectors (2,000 points, 50 clusters)
    {
        constexpr std::size_t kPoints = 2000;
        constexpr std::size_t kDim = 32;
        constexpr std::size_t kClusters = 50;
        constexpr std::size_t kQueries = 40;
        constexpr std::size_t kTopK = 10;

        std::mt19937 rng(42);
        std::normal_distribution<float> center_dist(0.0f, 3.0f);
        std::normal_distribution<float> noise_dist(0.0f, 0.25f);

        std::vector<std::vector<float>> centers(kClusters, std::vector<float>(kDim));
        for (auto& c : centers) {
            for (auto& x : c) x = center_dist(rng);
        }

        std::vector<collkal::Point> pts;
        pts.reserve(kPoints);
        for (std::size_t i = 0; i < kPoints; ++i) {
            const auto& c = centers[i % kClusters];
            std::vector<float> v(kDim);
            for (std::size_t d = 0; d < kDim; ++d) v[d] = c[d] + noise_dist(rng);
            pts.push_back({"p" + std::to_string(i), std::move(v), {}});
        }

        auto db = collkal::Database::open(root);
        collkal::CollectionConfig flat_cfg{"flat-bench", kDim, collkal::DistanceMetric::L2, collkal::IndexConfig::Flat, false};
        collkal::CollectionConfig hnsw_cfg{"hnsw-bench", kDim, collkal::DistanceMetric::L2, collkal::IndexConfig::HNSW, false, {16, 200, 64}};
        auto flat_c = db->create_collection(flat_cfg);
        auto hnsw_c = db->create_collection(hnsw_cfg);
        flat_c->upsert(pts);
        hnsw_c->upsert(pts);

        std::size_t hits_matched = 0;
        for (std::size_t q = 0; q < kQueries; ++q) {
            const auto& c = centers[(q * 7) % kClusters];
            std::vector<float> qv(kDim);
            for (std::size_t d = 0; d < kDim; ++d) qv[d] = c[d] + noise_dist(rng);

            auto exact = flat_c->search({qv, kTopK, false, false});
            auto approx = hnsw_c->search({qv, kTopK, false, false, 64});
            std::unordered_set<std::string> truth;
            for (const auto& r : exact) truth.insert(r.id);
            for (const auto& r : approx) {
                if (truth.count(r.id) > 0) ++hits_matched;
            }
        }
        double recall = static_cast<double>(hits_matched) / static_cast<double>(kQueries * kTopK);
        std::cout << "Clustered HNSW Recall@10: " << recall << "\n";
        REQUIRE(recall >= 0.90);
        db->close();
    }

    std::filesystem::remove_all(root);
    std::cout << "All Collkal C++20 unit tests passed.\n";
    return 0;
}
