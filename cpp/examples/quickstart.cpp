#include <collkal/collkal.hpp>
#include <filesystem>
#include <iostream>

int main() {
    auto root = std::filesystem::temp_directory_path() / "Collkal-Cpp-Example-DB";
    std::filesystem::remove_all(root);

    std::cout << "Collkal C++20 QuickStart\n";
    std::cout << "Database root: " << root.string() << "\n\n";

    auto db = collkal::Database::open(root, collkal::DatabaseConfig{collkal::DurabilityLevel::Strict});
    db->create_collection(collkal::CollectionConfig{
        "documents",
        3,
        collkal::DistanceMetric::Cosine,
        collkal::IndexConfig::Flat,
        true
    });

    auto documents = db->collection("documents");
    documents->upsert({
        {"intro", {1.0f, 0.0f, 0.0f}, {{"title", "Introduction"}}},
        {"guide", {0.9f, 0.1f, 0.0f}, {{"title", "User Guide"}}},
        {"api",   {0.0f, 1.0f, 0.0f}, {{"title", "API Reference"}}},
    });

    auto results = documents->search(collkal::SearchRequest{{1.0f, 0.05f, 0.0f}, 2, true, false});
    std::cout << "Nearest documents:\n";
    for (const auto& hit : results) {
        auto it = hit.payload.find("title");
        std::string title = it != hit.payload.end() ? it->second : "(untitled)";
        std::cout << "  " << hit.id << "  distance=" << hit.distance << "  title=" << title << "\n";
    }

    documents->seal();
    db->close();

    // Reopen the same root: catalog meta + sealed VECTORS.bin (CRC-32 verified) reload from disk.
    auto again = collkal::Database::open(root);
    auto reopened = again->collection("documents");
    std::cout << "\nReopened collections: [";
    auto names = again->list_collections();
    for (std::size_t i = 0; i < names.size(); ++i) {
        if (i > 0) std::cout << ", ";
        std::cout << names[i];
    }
    std::cout << "]\n";
    std::cout << "Live points after reopen (CRC-32 verified): " << reopened->count() << "\n";
    again->close();

    std::filesystem::remove_all(root);
    return 0;
}
