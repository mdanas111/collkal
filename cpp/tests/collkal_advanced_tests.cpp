#include <collkal/benchmark.hpp>
#include <collkal/bm25.hpp>
#include <collkal/c_api.h>
#include <collkal/collkal.hpp>
#include <collkal/embeddings.hpp>
#include <collkal/ivf.hpp>
#include <collkal/quantization.hpp>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {
void require(bool condition, const std::string& message, int line) {
    if (!condition) {
        std::cerr << "Advanced test failure at line " << line << ": " << message << "\n";
        std::exit(1);
    }
}
}  // namespace

#define REQUIRE(cond) require((cond), #cond, __LINE__)

int main() {
    // 1. Quantization (SQ8, BQ, PQ)
    const auto dataset = collkal::bench::generate_clustered_vectors(48, 16, 4, 0.2, 11);
    collkal::quant::ScalarQuantizer8 sq8(16);
    sq8.fit(dataset);
    const auto sq_stats = sq8.evaluate(dataset);
    REQUIRE(sq_stats.compression_ratio > 3.0);
    REQUIRE(sq_stats.mean_squared_error < 1e-3);

    collkal::quant::BinaryQuantizer bq(16);
    bq.fit(dataset);
    const auto b0 = bq.encode(dataset[0]);
    REQUIRE(collkal::quant::BinaryQuantizer::hamming_distance(b0, b0) == 0);

    collkal::quant::ProductQuantizer pq(16, 4, 8);
    pq.fit(dataset, 6, 11);
    const auto pq_stats = pq.evaluate(dataset);
    REQUIRE(pq_stats.compression_ratio > 2.0);
    const auto table = pq.build_distance_table(dataset[0]);
    REQUIRE(collkal::quant::ProductQuantizer::adc_distance(table, pq.encode(dataset[0])) >= 0.0f);

    // 2. IVFFlat
    collkal::IVFFlatIndex ivf(16, collkal::DistanceMetric::Cosine, 4, 2);
    ivf.train(dataset, 12, 11);
    for (std::size_t i = 0; i < dataset.size(); ++i) {
        std::string id = "p";
        id += std::to_string(i);
        ivf.upsert(id, dataset[i]);
    }
    const auto ivf_hits = ivf.search(dataset[0], 3);
    REQUIRE(!ivf_hits.empty());
    REQUIRE(ivf_hits[0].first == "p0");
    REQUIRE(ivf.stats().total_vectors == 48);

    // 3. BM25 + RRF
    collkal::text::BM25Index bm25;
    bm25.index_document("d1", "WAL crash recovery durability fsync");
    bm25.index_document("d2", "HNSW multi-layer navigable graph search");
    const auto bhits = bm25.search("wal durability", 2);
    REQUIRE(!bhits.empty());
    REQUIRE(bhits[0].id == "d1");
    const auto fused = collkal::text::reciprocal_rank_fusion(
        {{"d2", 0.1f}, {"d1", 0.2f}},
        bhits
    );
    REQUIRE(!fused.empty());
    REQUIRE(fused[0].id == "d1");

    // 4. Local embeddings + 2D PCA
    const auto e1 = collkal::embed::hash_embed("vector storage engine", 32);
    REQUIRE(e1.size() == 32);
    const auto pca = collkal::embed::project_pca_2d(dataset);
    REQUIRE(pca.size() == dataset.size());

    // 5. Benchmark suite
    const auto suite = collkal::bench::run_suite(48, 16, 8, 5);
    REQUIRE(suite.size() == 3);
    REQUIRE(std::fabs(suite[0].recall_at_k - 1.0) < 1e-6);

    // 6. C ABI round-trip
    auto root = std::filesystem::temp_directory_path() / "Collkal-Cpp-CApi-Test";
    std::filesystem::remove_all(root);
    collkal_db_t* db = collkal_db_open(root.c_str());
    REQUIRE(db != nullptr);
    collkal_collection_t* coll = collkal_create_collection(db, "capi", 3, 3, 1, 1);
    REQUIRE(coll != nullptr);
    const float v1[3] = {1.0f, 0.0f, 0.0f};
    const float v2[3] = {0.0f, 1.0f, 0.0f};
    REQUIRE(collkal_upsert_point(coll, "a", v1, 3) == 0);
    REQUIRE(collkal_upsert_point(coll, "b", v2, 3) == 0);
    REQUIRE(collkal_collection_count(coll) == 2);
    collkal_search_hit_t hits[2];
    const size_t nh = collkal_search(coll, v1, 3, 2, hits, 2);
    REQUIRE(nh == 2);
    REQUIRE(std::string(hits[0].id) == "a");
    REQUIRE(collkal_collection_seal(coll) == 1);
    size_t live = 0;
    REQUIRE(collkal_delete_point(coll, "b") == 0);
    REQUIRE(collkal_collection_compact(coll, &live) == 1);
    REQUIRE(live == 1);
    collkal_collection_free(coll);
    collkal_db_close(db);
    std::filesystem::remove_all(root);

    std::cout << "All Collkal C++20 advanced & C ABI tests passed.\n";
    return 0;
}
