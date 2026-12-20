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
        db->close();
    }

    std::filesystem::remove_all(root);
    std::cout << "All Collkal C++20 unit tests passed.\n";
    return 0;
}
