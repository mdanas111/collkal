#include <collkal/benchmark.hpp>
#include <collkal/bm25.hpp>
#include <collkal/collkal.hpp>
#include <collkal/embeddings.hpp>
#include <collkal/ivf.hpp>
#include <collkal/quantization.hpp>

#include <iomanip>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: collkal_cli <bench|embed|list|compact|gpu> [args...]\n";
        return 1;
    }
    const std::string cmd = argv[1];

    if (cmd == "bench") {
        const std::size_t n = argc >= 3 ? static_cast<std::size_t>(std::stoull(argv[2])) : 256;
        const std::size_t dim = argc >= 4 ? static_cast<std::size_t>(std::stoull(argv[3])) : 32;
        const auto results = collkal::bench::run_suite(n, dim, 32, 10);
        std::cout << std::left << std::setw(24) << "Index"
                  << std::right << std::setw(10) << "Build(ms)"
                  << std::setw(10) << "p50(ms)"
                  << std::setw(10) << "p95(ms)"
                  << std::setw(10) << "QPS"
                  << std::setw(10) << "Recall" << "\n";
        for (const auto& r : results) {
            std::cout << std::left << std::setw(24) << r.name
                      << std::right << std::fixed << std::setprecision(2) << std::setw(10) << r.build_ms
                      << std::setprecision(3) << std::setw(10) << r.p50_ms
                      << std::setw(10) << r.p95_ms
                      << std::setprecision(1) << std::setw(10) << r.qps
                      << std::setprecision(1) << std::setw(9) << (r.recall_at_k * 100.0) << "%\n";
        }
        return 0;
    }

    if (cmd == "embed" && argc >= 3) {
        const std::size_t dim = argc >= 4 ? static_cast<std::size_t>(std::stoull(argv[3])) : 16;
        const auto vec = collkal::embed::hash_embed(argv[2], dim);
        std::cout << "[";
        for (std::size_t i = 0; i < vec.size(); ++i) {
            if (i > 0) std::cout << ", ";
            std::cout << std::setprecision(5) << vec[i];
        }
        std::cout << "]\n";
        return 0;
    }

    if (cmd == "list" && argc >= 3) {
        auto db = collkal::Database::open(argv[2]);
        for (const auto& name : db->list_collections()) {
            auto c = db->collection(name);
            std::cout << name << "\tdim=" << c->config().dimension
                      << "\tindex=" << collkal::index_to_string(c->config().index)
                      << "\tpoints=" << c->count() << "\n";
        }
        db->close();
        return 0;
    }

    if (cmd == "compact" && argc >= 4) {
        auto db = collkal::Database::open(argv[2]);
        auto report = db->collection(argv[3])->compact();
        std::cout << "compacted=" << (report.compacted ? "true" : "false")
                  << " removed=" << report.removed_segments
                  << " dropped=" << report.tombstones_dropped
                  << " live=" << report.live_points << "\n";
        db->close();
        return 0;
    }

    if (cmd == "gpu") {
        const auto info = collkal::detect_compute_backend(); 
        std::cout << "backend=" << collkal::compute_backend_to_string(info.active_backend)
                  << " device=\"" << info.device_name << "\""
                  << " gpu_available=" << (info.gpu_available ? "true" : "false") << "\n";
        return 0;
    }

    std::cerr << "Unknown or incomplete command: " << cmd << "\n";
    return 1;
}
