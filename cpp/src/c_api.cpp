#include <collkal/c_api.h>
#include <collkal/collkal.hpp>

#include <cstring>
#include <memory>
#include <string>
#include <vector>

struct collkal_db {
    std::shared_ptr<collkal::Database> handle;
};

struct collkal_collection {
    std::shared_ptr<collkal::Collection> handle;
};

namespace {
thread_local std::string g_last_error;

void set_error(const char* msg) {
    g_last_error = msg ? msg : "unknown error";
}

collkal::DistanceMetric decode_metric(int code) {
    switch (code) {
        case 0: return collkal::DistanceMetric::L2;
        case 1: return collkal::DistanceMetric::L2Squared;
        case 2: return collkal::DistanceMetric::InnerProduct;
        default: return collkal::DistanceMetric::Cosine;
    }
}
}  // namespace

extern "C" {

uint32_t collkal_crc32(const uint8_t* data, size_t len) {
    if (!data && len > 0) return 0;
    return collkal::crc32_bytes(data, len);
}

collkal_db_t* collkal_db_open(const char* root_path) {
    if (!root_path) {
        set_error("root_path is null");
        return nullptr;
    }
    try {
        auto db = collkal::Database::open(root_path);
        return new collkal_db{std::move(db)};
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    }
}

void collkal_db_close(collkal_db_t* db) {
    if (!db) return;
    try {
        if (db->handle) db->handle->close();
    } catch (...) {
    }
    delete db;
}

collkal_collection_t* collkal_create_collection(
    collkal_db_t* db,
    const char* name,
    size_t dimension,
    int metric,
    int index_type,
    int normalize_vectors
) {
    if (!db || !db->handle || !name) {
        set_error("invalid argument");
        return nullptr;
    }
    try {
        collkal::CollectionConfig cfg;
        cfg.name = name;
        cfg.dimension = dimension;
        cfg.metric = decode_metric(metric);
        cfg.index = (index_type == 1) ? collkal::IndexConfig::HNSW : collkal::IndexConfig::Flat;
        cfg.normalize_vectors = normalize_vectors != 0;
        auto coll = db->handle->create_collection(cfg);
        return new collkal_collection{std::move(coll)};
    } catch (const std::exception& e) { 
        set_error(e.what());
        return nullptr;
    }
}

collkal_collection_t* collkal_get_collection(collkal_db_t* db, const char* name) {
    if (!db || !db->handle || !name) {
        set_error("invalid argument");
        return nullptr;
    }
    try {
        auto coll = db->handle->collection(name);
        return new collkal_collection{std::move(coll)};
    } catch (const std::exception& e) {
        set_error(e.what());
        return nullptr;
    }
}

void collkal_collection_free(collkal_collection_t* coll) {
    delete coll;
}

int collkal_upsert_point(
    collkal_collection_t* coll,
    const char* id,
    const float* vector,
    size_t dimension
) {
    if (!coll || !coll->handle || !id || !vector) {
        set_error("invalid argument");
        return -1;
    }
    try {
        collkal::Point pt;
        pt.id = id;
        pt.vector.assign(vector, vector + dimension);
        coll->handle->upsert({std::move(pt)});
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    }
}

int collkal_delete_point(collkal_collection_t* coll, const char* id) {
    if (!coll || !coll->handle || !id) {
        set_error("invalid argument");
        return -1;
    }
    try {
        coll->handle->remove({std::string(id)});
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    }
}

size_t collkal_collection_count(const collkal_collection_t* coll) {
    if (!coll || !coll->handle) return 0;
    return coll->handle->count();
}

int collkal_collection_seal(collkal_collection_t* coll) {
    if (!coll || !coll->handle) {
        set_error("invalid argument");
        return -1;
    }
    try {
        return coll->handle->seal() ? 1 : 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    }
}

int collkal_collection_compact(collkal_collection_t* coll, size_t* out_live_points) {
    if (!coll || !coll->handle) {
        set_error("invalid argument");
        return -1;
    }
    try {
        auto report = coll->handle->compact();
        if (out_live_points) *out_live_points = report.live_points;
        return report.compacted ? 1 : 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    }
}

size_t collkal_search(
    const collkal_collection_t* coll,
    const float* query,
    size_t dimension,
    size_t k,
    collkal_search_hit_t* out_hits,
    size_t max_hits
) {
    if (!coll || !coll->handle || !query || !out_hits || max_hits == 0) {
        set_error("invalid argument");
        return 0;
    }
    try {
        collkal::SearchRequest req;
        req.vector.assign(query, query + dimension);
        req.k = k;
        auto hits = coll->handle->search(req);
        const size_t n = std::min(hits.size(), max_hits);
        for (size_t i = 0; i < n; ++i) {
            std::memset(out_hits[i].id, 0, sizeof(out_hits[i].id));
            std::strncpy(out_hits[i].id, hits[i].id.c_str(), sizeof(out_hits[i].id) - 1);
            out_hits[i].distance = hits[i].distance;
        }
        return n;
    } catch (const std::exception& e) {
        set_error(e.what());
        return 0;
    }
}

const char* collkal_last_error(void) {
    return g_last_error.c_str();
}

}  // extern "C"
