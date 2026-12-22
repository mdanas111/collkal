#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct collkal_db collkal_db_t;
typedef struct collkal_collection collkal_collection_t;

typedef struct collkal_search_hit {
    char id[256];
    float distance;
} collkal_search_hit_t;

/* Metric codes: 0=l2, 1=l2Squared, 2=innerProduct, 3=cosine */
/* Index codes:  0=flat, 1=hnsw */

uint32_t collkal_crc32(const uint8_t* data, size_t len);

collkal_db_t* collkal_db_open(const char* root_path);
void collkal_db_close(collkal_db_t* db);

collkal_collection_t* collkal_create_collection(
    collkal_db_t* db,
    const char* name,
    size_t dimension,
    int metric,
    int index_type,
    int normalize_vectors
);

collkal_collection_t* collkal_get_collection(collkal_db_t* db, const char* name);
void collkal_collection_free(collkal_collection_t* coll);

int collkal_upsert_point(
    collkal_collection_t* coll,
    const char* id,
    const float* vector,
    size_t dimension
);

int collkal_delete_point(collkal_collection_t* coll, const char* id);
size_t collkal_collection_count(const collkal_collection_t* coll);

int collkal_collection_seal(collkal_collection_t* coll);
int collkal_collection_compact(collkal_collection_t* coll, size_t* out_live_points);

size_t collkal_search(
    const collkal_collection_t* coll,
    const float* query,
    size_t dimension,
    size_t k,
    collkal_search_hit_t* out_hits,
    size_t max_hits
);

const char* collkal_last_error(void);

#ifdef __cplusplus
}
#endif
