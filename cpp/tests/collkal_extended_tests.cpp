#include <collkal/anomaly.hpp>
#include <collkal/cache.hpp>
#include <collkal/clustering_eval.hpp>
#include <collkal/compression.hpp>
#include <collkal/eval.hpp>
#include <collkal/formats.hpp>
#include <collkal/kd_tree.hpp>
#include <collkal/linalg.hpp>
#include <collkal/lsh.hpp>
#include <collkal/metrics.hpp>
#include <collkal/multivector.hpp>
#include <collkal/planner.hpp>
#include <collkal/rp_tree.hpp>
#include <collkal/sharding.hpp>
#include <collkal/sparse.hpp>
#include <collkal/telemetry.hpp>
#include <collkal/versioning.hpp>
#include <collkal/wal_tools.hpp>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

void require(bool condition, const std::string& message, int line) {
    if (!condition) {
        std::cerr << "Extended test failure at line " << line << ": " << message << "\n";
        std::exit(1);
    }
}

#define REQUIRE(cond) require((cond), #cond, __LINE__)

bool approx(double a, double b, double eps = 1e-5) {
    return std::abs(a - b) <= eps;
}

std::vector<std::vector<float>> make_random_vectors(std::size_t n, std::size_t dim, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<std::vector<float>> out(n, std::vector<float>(dim, 0.0f));
    for (auto& v : out) {
        for (float& x : v) {
            x = dist(rng);
        }
    }
    return out;
}

std::string make_id(const char* prefix, std::size_t index) {
    std::string out(prefix);
    out += std::to_string(index);
    return out;
}

void test_metrics() {
    using namespace collkal::metrics;
    const std::vector<float> a{1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> b{2.0f, 3.0f, 4.0f, 5.0f};
    const std::vector<float> unit_x{1.0f, 0.0f, 0.0f};
    const std::vector<float> unit_y{0.0f, 1.0f, 0.0f};

    REQUIRE(approx(cosine_similarity(unit_x, unit_x), 1.0));
    REQUIRE(approx(cosine_similarity(unit_x, unit_y), 0.0));
    REQUIRE(approx(cosine_distance(unit_x, unit_y), 1.0));
    REQUIRE(approx(euclidean(a, b), 2.0));
    REQUIRE(approx(squared_euclidean(a, b), 4.0));
    REQUIRE(approx(manhattan(a, b), 4.0));
    REQUIRE(approx(chebyshev(a, b), 1.0));
    REQUIRE(approx(minkowski(a, b, 2.0), 2.0));
    REQUIRE(approx(minkowski(a, b, 1.0), 4.0));
    REQUIRE(approx(dot_product(a, b), 40.0));
    REQUIRE(approx(negative_dot_product(a, b), -40.0));
    REQUIRE(approx(correlation_distance(a, b), 0.0, 1e-6));
    REQUIRE(approx(bray_curtis(a, a), 0.0));
    REQUIRE(approx(canberra(a, a), 0.0));
    REQUIRE(approx(jensen_shannon(a, a), 0.0));
    REQUIRE(approx(hellinger(a, a), 0.0));
    REQUIRE(approx(symmetric_kl(a, a), 0.0));

    const std::vector<float> bin_a{1.0f, 0.0f, 1.0f, 0.0f};
    const std::vector<float> bin_b{1.0f, 1.0f, 0.0f, 0.0f};
    REQUIRE(approx(hamming(bin_a, bin_b), 2.0));
    REQUIRE(approx(jaccard_binary(bin_a, bin_b), 2.0 / 3.0));

    const auto norm_a = normalize_l2(a);
    REQUIRE(approx(l2_norm(norm_a), 1.0, 1e-5));
    REQUIRE(parse_metric("jsd") == MetricKind::JensenShannon);
    REQUIRE(parse_metric("l1") == MetricKind::Manhattan);
    REQUIRE(compute_metric(MetricKind::Euclidean, a, b) == euclidean(a, b));

    const auto pmat = pairwise_distance_matrix({unit_x, unit_y, a.size() == 3 ? a : std::vector<float>{0.0f, 0.0f, 1.0f}});
    REQUIRE(pmat.size() == 3);
    REQUIRE(approx(pmat[0][1], std::sqrt(2.0)));
    REQUIRE(approx(pmat[1][0], std::sqrt(2.0)));
    const auto sum = summarize_pairwise({unit_x, unit_y, {0.0f, 0.0f, 1.0f}}, MetricKind::Euclidean);
    REQUIRE(approx(sum.mean_value, std::sqrt(2.0)));
}

void test_linalg() {
    using namespace collkal::linalg;
    Matrix id = Matrix::identity(4);
    REQUIRE(approx(id.trace(), 4.0));
    REQUIRE(approx(id.frobenius_norm(), 2.0));

    Matrix spd(3, 3, 0.0);
    spd(0, 0) = 4.0; spd(0, 1) = 1.0; spd(0, 2) = 0.0;
    spd(1, 0) = 1.0; spd(1, 1) = 3.0; spd(1, 2) = 1.0;
    spd(2, 0) = 0.0; spd(2, 1) = 1.0; spd(2, 2) = 2.0;
    const auto l = cholesky(spd);
    const auto reconstructed = matmul(l, l.transpose());
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            REQUIRE(approx(reconstructed(r, c), spd(r, c), 1e-6));
        }
    }

    const std::vector<double> rhs{1.0, 2.0, 3.0};
    const auto sol = solve_cholesky(spd, rhs);
    const auto check = matvec(spd, sol);
    for (std::size_t i = 0; i < 3; ++i) {
        REQUIRE(approx(check[i], rhs[i], 1e-6));
    }

    // Simple ridge regression y = 2*x0 + 3*x1
    Matrix x(4, 2, 0.0);
    x(0, 0) = 1.0; x(0, 1) = 0.0;
    x(1, 0) = 0.0; x(1, 1) = 1.0;
    x(2, 0) = 2.0; x(2, 1) = 1.0;
    x(3, 0) = 1.0; x(3, 1) = 2.0;
    const std::vector<double> y{2.0, 3.0, 7.0, 8.0};
    const auto w = ridge_regression(x, y, 1e-6);
    REQUIRE(approx(w[0], 2.0, 1e-3));
    REQUIRE(approx(w[1], 3.0, 1e-3));

    const auto pairs = top_eigenpairs(spd, 2);
    REQUIRE(pairs.size() == 2);
    REQUIRE(pairs[0].value >= pairs[1].value);

    const auto vecs = make_random_vectors(24, 8, 7);
    const auto projected = pca_project(vecs, 3);
    REQUIRE(projected.rows == 24 && projected.cols == 3);

    RandomProjector rp(8, 4, 123);
    const auto pbatch = rp.project_batch(vecs);
    REQUIRE(pbatch.size() == 24 && pbatch[0].size() == 4);
}

void test_compression() {
    using namespace collkal::compression;
    const auto vecs = make_random_vectors(16, 32, 19);
    const auto fp16 = encode_fp16(vecs[0]);
    const auto dec16 = decode_fp16(fp16);
    REQUIRE(dec16.size() == vecs[0].size());
    REQUIRE(compute_cosine(vecs[0], dec16) > 0.9999);

    const auto bf16 = encode_bf16(vecs[0]);
    const auto dec_bf = decode_bf16(bf16);
    REQUIRE(compute_cosine(vecs[0], dec_bf) > 0.999);

    const auto int4 = encode_int4(vecs[0]);
    const auto dec4 = decode_int4(int4);
    REQUIRE(int4.byte_size() < vecs[0].size() * sizeof(float));
    REQUIRE(compute_cosine(vecs[0], dec4) > 0.95);

    const auto s0 = encode_sign_bits(vecs[0]);
    const auto s1 = encode_sign_bits(vecs[1]);
    REQUIRE(bit_hamming_distance(s0, s0) == 0);
    REQUIRE(bit_hamming_distance(s0, s1) <= 32);

    const auto reports = benchmark_codecs(vecs);
    REQUIRE(reports.size() == 3);
    REQUIRE(reports[0].compression_ratio == 2.0);
    REQUIRE(reports[2].compression_ratio > 4.0);
}

void test_eval() {
    using namespace collkal::eval;
    QueryJudgment j1{"q1", {"d1", "d3"}, {{"d1", 2.0}, {"d3", 1.0}}};
    QueryJudgment j2{"q2", {"d2"}, {}};
    std::unordered_map<std::string, std::vector<std::string>> run_a{
        {"q1", {"d1", "d2", "d3", "d4"}},
        {"q2", {"d2", "d1", "d5", "d6"}},
    };
    std::unordered_map<std::string, double> lats{{"q1", 1.5}, {"q2", 2.5}};
    const auto rep = evaluate_run("hnsw", {j1, j2}, run_a, 3, &lats);
    REQUIRE(approx(rep.mean_recall, 1.0));
    REQUIRE(approx(rep.mrr, 1.0));
    REQUIRE(approx(rep.mean_hit_rate, 1.0));
    REQUIRE(rep.mean_ndcg > 0.9);
    REQUIRE(approx(rep.latency_p50_ms, 2.0));
    const auto md = format_markdown_table({rep});
    REQUIRE(md.find("| hnsw |") != std::string::npos);
}

void test_trees() {
    const auto vecs = make_random_vectors(64, 6, 31);
    collkal::kd_tree::KDTree kd(6);
    std::vector<collkal::kd_tree::KDEntry> entries;
    for (std::size_t i = 0; i < vecs.size(); ++i) {
        entries.push_back({make_id("pt", i), vecs[i]});
    }
    kd.build(entries);
    REQUIRE(kd.size() == 64);
    REQUIRE(kd.depth() >= 1);

    const auto knn = kd.knn(vecs[5], 3);
    REQUIRE(knn.size() == 3);
    REQUIRE(knn[0].id == "pt5");
    REQUIRE(approx(knn[0].distance, 0.0, 1e-5));

    const auto rad = kd.radius_search(vecs[5], 0.01);
    REQUIRE(!rad.empty());
    REQUIRE(rad[0].id == "pt5");

    collkal::rp_tree::RandomProjectionForest forest(6, 12, 8, 42);
    for (std::size_t i = 0; i < vecs.size(); ++i) {
        forest.add(make_id("rp", i), vecs[i]);
    }
    forest.build();
    REQUIRE(forest.built());
    REQUIRE(forest.node_count() > 0);
    const auto hits = forest.search(vecs[10], 5);
    REQUIRE(!hits.empty());
    REQUIRE(hits[0].id == "rp10");
}

void test_sparse_and_multivector() {
    using namespace collkal::sparse;
    SparseVector s1({0, 2, 5}, {1.0f, 2.0f, 3.0f});
    SparseVector s2({2, 4, 5}, {4.0f, 1.0f, 2.0f});
    REQUIRE(approx(sparse_dot(s1, s2), 14.0));
    REQUIRE(sparse_cosine(s1, s1) > 0.999);
    const auto sum = sparse_add(s1, s2);
    REQUIRE(sum.nnz() == 4);
    const auto pruned = s1.prune_top_k(2);
    REQUIRE(pruned.nnz() == 2);
    const auto dense = s1.to_dense(8);
    REQUIRE(SparseVector::from_dense(dense).nnz() == 3);

    const auto csr = CSRMatrix::from_vectors({s1, s2});
    REQUIRE(csr.num_rows() == 2);
    const auto mv = csr.matvec(s2);
    REQUIRE(approx(mv[0], 14.0));

    SparseInvertedIndex sidx;
    sidx.upsert("d1", s1);
    sidx.upsert("d2", s2);
    REQUIRE(sidx.size() == 2);
    const auto shits = sidx.search(s2, 2);
    REQUIRE(!shits.empty() && shits[0].id == "d2");
    REQUIRE(sidx.erase("d1"));
    REQUIRE(sidx.size() == 1);

    const auto fused = fuse_sparse_and_dense({{"d1", 10.0}, {"d2", 2.0}}, {{"d2", 0.9}, {"d3", 0.5}}, 0.5, 3);
    REQUIRE(fused.size() == 3);

    // MultiVector ColBERT MaxSim
    using namespace collkal::multivector;
    auto q = MultiVector::from_raw({{1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}});
    auto d_good = MultiVector::from_raw({{1.0f, 0.0f, 0.0f}, {0.0f, 0.98f, 0.1f}});
    auto d_bad = MultiVector::from_raw({{0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}});
    REQUIRE(maxsim(q, d_good) > maxsim(q, d_bad));
    REQUIRE(approx(maxsim(q, q, true), 1.0, 1e-5));
    const auto aligns = align_tokens(q, d_good);
    REQUIRE(aligns.size() == 2);
    REQUIRE(aligns[0].doc_idx == 0 && aligns[1].doc_idx == 1);

    MultiVectorIndex mvidx(3);
    mvidx.upsert("good", d_good);
    mvidx.upsert("bad", d_bad);
    const auto mvhits = mvidx.search(q, 2, 1);
    REQUIRE(!mvhits.empty());
    REQUIRE(mvhits[0].id == "good");
}

void test_cache_and_sharding() {
    using namespace collkal::cache;
    LRUTTLCache<int> lru(2, std::chrono::milliseconds(50));
    lru.put("a", 1);
    lru.put("b", 2);
    REQUIRE(lru.get("a").value() == 1);
    lru.put("c", 3);  // evicts "b"
    REQUIRE(!lru.get("b").has_value());
    REQUIRE(lru.get("c").value() == 3);
    std::this_thread::sleep_for(std::chrono::milliseconds(70));
    REQUIRE(!lru.get("a").has_value());
    REQUIRE(lru.stats().expirations >= 1);

    SemanticQueryCache<std::string> sqc(8, 0.95);
    sqc.store("k1", "tenant-a", {1.0f, 0.0f, 0.0f}, "hit-a");
    const auto hit = sqc.lookup("tenant-a", {0.99f, 0.05f, 0.0f});
    REQUIRE(hit.value.has_value() && *hit.value == "hit-a");
    const auto cross = sqc.lookup("tenant-b", {1.0f, 0.0f, 0.0f});
    REQUIRE(!cross.value.has_value());

    using namespace collkal::sharding;
    HashRing r1(32);
    r1.add_node("s0");
    r1.add_node("s1");
    r1.add_node("s2");
    const auto placement = r1.locate("doc-42", 2);
    REQUIRE(!placement.primary.empty());
    REQUIRE(placement.replicas.size() == 1);
    REQUIRE(placement.primary != placement.replicas[0]);

    HashRing r2 = r1;
    r2.add_node("s3");
    std::vector<std::string> keys;
    for (int i = 0; i < 200; ++i) {
        keys.push_back(make_id("key", static_cast<std::size_t>(i)));
    }
    const auto plan = plan_rebalance(r1, r2, keys);
    REQUIRE(plan.churn_ratio > 0.05 && plan.churn_ratio < 0.55);

    using Hit = std::pair<std::string, double>;
    const auto merged = merge_ranked_shards<Hit>(
        {{{"a", 0.7}, {"b", 0.9}}, {{"b", 0.95}, {"c", 0.8}}},
        [](const Hit& h) { return h.first; },
        [](const Hit& h) { return h.second; },
        2,
        true);
    REQUIRE(merged.size() == 2);
    REQUIRE(merged[0].first == "b" && approx(merged[0].second, 0.95));
}

void test_formats_wal_and_telemetry() {
    using namespace collkal::formats;
    const auto fvecs_in = make_random_vectors(5, 4, 17);
    const auto fvecs_out = decode_fvecs(encode_fvecs(fvecs_in));
    REQUIRE(fvecs_out.size() == 5 && approx(fvecs_out[2][3], fvecs_in[2][3]));

    const std::vector<std::vector<std::int32_t>> ivecs_in{{1, 2, 3}, {4, 5, 6}};
    REQUIRE(decode_ivecs(encode_ivecs(ivecs_in)) == ivecs_in);

    const std::vector<std::vector<std::uint8_t>> bvecs_in{{0, 127, 255}, {42, 7, 9}};
    REQUIRE(decode_bvecs(encode_bvecs(bvecs_in)) == bvecs_in);

    VectorBundle bundle{"cosine", 4, {"a", "b"}, {fvecs_in[0], fvecs_in[1]}};
    auto raw = encode_bundle(bundle);
    const auto decoded = decode_bundle(raw);
    REQUIRE(decoded.metric == "cosine" && decoded.ids.size() == 2);
    raw[raw.size() - 1] ^= 0xFFu;
    bool threw = false;
    try {
        (void)decode_bundle(raw);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    REQUIRE(threw);

    // WAL tools
    using namespace collkal::wal_tools;
    auto stream = encode_frame(kOpUpsert, R"({"id":"p1"})");
    const auto f2 = encode_frame(kOpDelete, R"({"id":"p2"})");
    stream.insert(stream.end(), f2.begin(), f2.end());
    const auto clean = scan_wal(stream);
    REQUIRE(clean.is_clean() && clean.frames.size() == 2);
    REQUIRE(plan_repair(clean).action == "none");

    const auto torn = simulate_torn_tail(stream, 5);
    const auto damaged = scan_wal(torn);
    REQUIRE(!damaged.is_clean() && damaged.frames.size() == 1);
    const auto rplan = plan_repair(damaged);
    REQUIRE(rplan.action == "truncate" && rplan.valid_frames == 1);

    // Telemetry
    collkal::telemetry::MetricsRegistry reg;
    reg.inc("queries", 5);
    reg.set_gauge("active_points", 128.0);
    {
        collkal::telemetry::ScopedTimer timer(reg.histogram("search_ms"));
        reg.histogram("search_ms").observe(1.2);
        reg.histogram("search_ms").observe(4.8);
    }
    const auto json = reg.to_json();
    REQUIRE(json.find("\"queries\":5") != std::string::npos);
    REQUIRE(json.find("\"search_ms\"") != std::string::npos);
}

void test_lsh_and_anomaly() {
    const auto vecs = make_random_vectors(40, 8, 55);
    collkal::lsh::CosineLSHIndex clsh(8, 12, 8, 42);
    for (std::size_t i = 0; i < vecs.size(); ++i) {
        clsh.add(make_id("c", i), vecs[i]);
    }
    REQUIRE(clsh.size() == 40);
    const auto chits = clsh.query(vecs[3], 3, 2);
    REQUIRE(!chits.empty() && chits[0].id == "c3");
    REQUIRE(clsh.erase("c3"));

    collkal::lsh::EuclideanLSHIndex elsh(8, 10, 3, 2.5, 99);
    for (std::size_t i = 0; i < vecs.size(); ++i) {
        elsh.add(make_id("e", i), vecs[i]);
    }
    const auto ehits = elsh.query(vecs[7], 3);
    REQUIRE(!ehits.empty() && ehits[0].id == "e7");

    // Anomaly detection with one clear far outlier
    std::vector<std::string> ids;
    std::vector<std::vector<float>> pts;
    for (std::size_t i = 0; i < 15; ++i) {
        ids.push_back(make_id("in", i));
        pts.push_back({static_cast<float>(i) * 0.02f, static_cast<float>(i % 3) * 0.02f, 0.01f});
    }
    ids.push_back("outlier");
    pts.push_back({10.0f, 10.0f, 10.0f});

    const auto zres = collkal::anomaly::centroid_zscore_outliers(ids, pts, 2.0);
    REQUIRE(zres[0].id == "outlier" && zres[0].is_anomaly);
    const auto kres = collkal::anomaly::knn_distance_outliers(ids, pts, 4, 2.0);
    REQUIRE(kres[0].id == "outlier" && kres[0].is_anomaly);
    const auto lres = collkal::anomaly::local_outlier_factor(ids, pts, 4, 2.0);
    REQUIRE(lres[0].id == "outlier" && lres[0].is_anomaly);
    const auto mres = collkal::anomaly::mahalanobis_outliers(ids, pts, 1e-2, 0.9);
    REQUIRE(mres[0].id == "outlier");
}

void test_clustering_eval() {
    using namespace collkal::clustering_eval;
    const std::vector<std::vector<float>> pts{
        {0.0f, 0.0f}, {0.1f, 0.0f}, {0.0f, 0.1f},
        {5.0f, 5.0f}, {5.1f, 5.0f}, {5.0f, 5.1f},
    };
    const std::vector<int> labels{0, 0, 0, 1, 1, 1};
    const auto rep = evaluate_clustering(pts, labels);
    REQUIRE(rep.silhouette > 0.9);
    REQUIRE(rep.davies_bouldin < 0.1);
    REQUIRE(rep.calinski_harabasz > 100.0);
    REQUIRE(approx(adjusted_rand_index(labels, {1, 1, 1, 0, 0, 0}), 1.0));
}

void test_planner_and_versioning() {
    collkal::planner::CollectionProfile prof;
    prof.num_vectors = 50000;
    prof.dimension = 128;
    prof.has_bm25 = true;
    prof.tombstone_ratio = 0.3;
    collkal::planner::QueryShape qs;
    qs.top_k = 10;
    qs.has_text_query = true;
    qs.has_filter = true;
    qs.estimated_selectivity = 0.05;
    const auto plan = collkal::planner::plan_query(prof, qs);
    REQUIRE(plan.index_strategy == "hybrid_rrf");
    REQUIRE(plan.filter_strategy == "pre_filter");
    REQUIRE(plan.suggest_compaction);
    REQUIRE(collkal::planner::explain_plan(plan).find("hybrid_rrf") != std::string::npos);

    collkal::versioning::VersionHistory hist("kb");
    const std::uint32_t d1 = collkal::versioning::digest_point("p1", {1.0f, 0.0f}, "{\"v\":1}");
    const std::uint32_t d2 = collkal::versioning::digest_point("p2", {0.0f, 1.0f}, "{\"v\":1}");
    const std::uint32_t d1_v2 = collkal::versioning::digest_point("p1", {1.0f, 0.0f}, "{\"v\":2}");
    const std::uint32_t d3 = collkal::versioning::digest_point("p3", {0.5f, 0.5f}, "{\"v\":1}");
    const auto c1 = hist.commit({{"p1", d1}, {"p2", d2}}, "init", "v1");
    const auto c2 = hist.commit({{"p1", d1_v2}, {"p3", d3}}, "update");
    const auto diff = hist.diff("v1", c2.version_id);
    REQUIRE(diff.added.size() == 1 && diff.added[0] == "p3");
    REQUIRE(diff.updated.size() == 1 && diff.updated[0] == "p1");
    REQUIRE(diff.deleted.size() == 1 && diff.deleted[0] == "p2");
    const auto rb = hist.rollback_plan(c1.version_id);
    REQUIRE(rb.restore_ids.size() == 2 && rb.delete_ids.size() == 1);
    REQUIRE(hist.lineage().size() == 2);
}

}  // namespace

int main() {
    test_metrics();
    test_linalg();
    test_compression();
    test_eval();
    test_trees();
    test_sparse_and_multivector();
    test_cache_and_sharding();
    test_formats_wal_and_telemetry();
    test_lsh_and_anomaly();
    test_clustering_eval();
    test_planner_and_versioning();
    std::cout << "All Collkal C++20 extended subsystem tests passed.\n";
    return 0;
}
