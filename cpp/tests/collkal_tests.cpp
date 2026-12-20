#include <collkal/collkal.hpp>
#include <cassert>
#include <cmath>
#include <filesystem>
#include <iostream>

int main() {
    // 1. IEEE CRC-32 check vector "123456789" -> 0xCBF43926
    assert(collkal::crc32_string("123456789") == 0xCBF43926u);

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
        assert(hits.size() == 2);
        assert(hits[0].id == "a");
        assert(std::fabs(hits[0].distance) < 1e-5f);
        assert(coll->seal());
        db->close();
    }

    // 3. Reopen verifies VECTORS.bin CRC-32 and restores points
    {
        auto db = collkal::Database::open(root);
        auto coll = db->collection("docs");
        assert(coll->count() == 2);
        coll->remove({"b"});
        assert(coll->count() == 1);
        db->close();
    }

    // 4. Reopen again replays WAL delete
    {
        auto db = collkal::Database::open(root);
        auto coll = db->collection("docs");
        assert(coll->count() == 1);
        db->close();
    }

    std::filesystem::remove_all(root);
    std::cout << "All Collkal C++20 unit tests passed.\n";
    return 0;
}
