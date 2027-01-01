#include <collkal/benchmark.hpp>
#include <collkal/clustering.hpp>
#include <collkal/collkal.hpp>
#include <collkal/query.hpp>
#include <collkal/simd.hpp>
#include <collkal/snapshot.hpp>
#include <collkal/thread_pool.hpp>

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {
void require(bool condition, const std::string& message, int line) {
    if (!condition) {
        std::cerr << "Stress test failure at line " << line << ": " << message << "\n";
        std::exit(1);
    }
}
}  // namespace

#define REQUIRE(cond) require((cond), #cond, __LINE__)

int main() {
    // 1. Filter DSL parser & evaluator
    auto f1 = collkal::query::parse_filter("category == \"guide\" AND year >= 2025 AND title CONTAINS 'wal'");
    REQUIRE(f1.combinator == collkal::FilterCombinator::And);
    REQUIRE(f1.conditions.size() == 3);
    REQUIRE(collkal::detail::matches_filter({{"category", "guide"}, {"year", "2026"}, {"title", "WAL Guide"}}, f1));
    REQUIRE(!collkal::detail::matches_filter({{"category", "guide"}, {"year", "2024"}, {"title", "WAL Guide"}}, f1));
    auto f2 = collkal::query::parse_filter("tag IN ['core', 'search']");
    REQUIRE(f2.conditions.size() == 1);
    REQUIRE(collkal::detail::matches_filter({{"tag", "search"}}, f2));
    REQUIRE(!collkal::query::explain_filter(f1).empty());

    // 2. SIMD-friendly kernels & batch distances
    std::vector<float> a = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    std::vector<float> b = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    REQUIRE(std::fabs(collkal::simd::dot_product(a.data(), b.data(), a.size()) - 55.0f) < 1e-4f);
    REQUIRE(std::fabs(collkal::simd::l2_squared(a.data(), b.data(), a.size())) < 1e-5f);
    REQUIRE(std::fabs(collkal::simd::cosine_distance(a.data(), b.data(), a.size())) < 1e-5f);

    // 3. ThreadPool & parallel_for
    collkal::parallel::ThreadPool pool(2);
    std::atomic<int> acc{0};
    collkal::parallel::parallel_for(200, pool, [&](std::size_t idx) { acc.fetch_add(static_cast<int>(idx), std::memory_order_relaxed); });
    REQUIRE(acc.load() == (199 * 200) / 2);

    // 4. Clustering, near-duplicates, outliers
    const auto vecs = collkal::bench::generate_clustered_vectors(24, 8, 3, 0.2, 9);
    std::vector<std::pair<std::string, std::vector<float>>> named;
    for (std::size_t i = 0; i < vecs.size(); ++i) {
        std::string id = "v";
        id += std::to_string(i);
        named.emplace_back(id, vecs[i]);
    }
    named.emplace_back("v0_dup", vecs[0]);
    const auto clusters = collkal::cluster::cluster_points(named, 3, collkal::DistanceMetric::Cosine, 12, 9); 
    REQUIRE(!clusters.empty());
    const auto dups = collkal::cluster::find_near_duplicates(named, collkal::DistanceMetric::Cosine, 1e-4f);
    REQUIRE(!dups.empty());
    REQUIRE(collkal::cluster::find_outliers(named, collkal::DistanceMetric::Cosine, 3).size() == 3);

    // 5. Multi-segment stress test + snapshot export + doctor integrity check
    auto root = std::filesystem::temp_directory_path() / "Collkal-Cpp-Stress-Test";
    std::filesystem::remove_all(root);
    {
        auto db = collkal::Database::open(root, collkal::DatabaseConfig{collkal::DurabilityLevel::Balanced});
        collkal::CollectionConfig cfg;
        cfg.name = "stress";
        cfg.dimension = 8;
        cfg.metric = collkal::DistanceMetric::Cosine;
        cfg.index = collkal::IndexConfig::HNSW;
        cfg.normalize_vectors = true;
        auto coll = db->create_collection(cfg);

        for (std::size_t wave = 0; wave < 4; ++wave) {
            std::vector<collkal::Point> batch;
            for (std::size_t i = 0; i < 15; ++i) {
                std::string id = "p"; 
                id += std::to_string(wave * 10 + i);
                batch.push_back({id, vecs[(wave * 5 + i) % vecs.size()], {{"wave", std::to_string(wave)}}});
            }
            coll->upsert(batch);
            REQUIRE(coll->seal());
        }

        const auto pre_report = collkal::diag::run_doctor(root);
        REQUIRE(pre_report.healthy);
        REQUIRE(pre_report.verified_segments == 4);
        REQUIRE(!collkal::diag::export_collection_json(*coll).empty());

        auto compact_rep = coll->compact(); 
        REQUIRE(compact_rep.compacted);
        REQUIRE(compact_rep.removed_segments == 4);

        const auto post_report = collkal::diag::run_doctor(root);
        REQUIRE(post_report.healthy);
        REQUIRE(post_report.verified_segments == 1);
        db->close();
    }
    std::filesystem::remove_all(root);

    std::cout << "All Collkal C++20 stress & subsystem tests passed.\n";
    return 0;
}
