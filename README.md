# Collkal

Collkal library for in-process vector storage and nearest-neighbor search.

Collections hold dense vectors with optional metadata. Search returns the closest
points under a chosen distance metric. The library is designed for embedding use
in **Python**, **C++**, and full-stack Node.js / TypeScript applications.

## Status

- Multi-collection `Database` API (`collkal::Database` in C++20, `CollkalDatabase` in Python 3, `NodeCollkalDatabase` in Node.js) with **exact** (`flat`) and **HNSW** approximate search
- Metrics: Euclidean (L2 / L2²), inner product, cosine
- Optional on-disk root when you open with a directory path:
  catalog metadata (`DB_META.json`, `CATALOG.json`, `collections/<name>/COLL_META.json`)
  plus per-collection **WAL** (`wal/wal.log`) so upserts/deletes survive reopen
- **Durability levels** (`relaxed` / `balanced` default / `strict`): control when the WAL is fsynced; `checkpoint()` and clean `close()` fsync for all levels
- **Seal**: `checkpoint()` / `seal()` / size thresholds flush the mutable overlay to a new
  sealed segment (`VECTORS.bin` / `IDS.bin` / `PAYLOAD.bin` / `TOMBSTONES.bin` +
  `SEGMENT_META.json`), atomically append it to `MANIFEST.json`, and reclaim the WAL
- **Search & Compaction**: Search merges top-k across sealed segments + the mutable overlay
  (last write wins; tombstones hide deleted sealed ids); `compact()` merges sealed segments and strips tombstones in C++20, Python 3, and Node.js
- **Recovery** on open: torn WAL tails are truncated; segment directories not listed
  in `MANIFEST.json` are ignored and removed; leftover `*.tmp` publish files are
  discarded; checksum failure on a listed segment file fails closed (`corrupted`)
- **GPU Acceleration** (optional, with automatic CPU fallback):
  - **Browser WebGPU**: WGSL compute shaders (`src/engine/gpu.ts`) for `l2`, `l2Squared`, `innerProduct`, and `cosine` batch distance scans in the Benchmark workbench
  - **C++20 CUDA**: Optional NVIDIA CUDA kernel (`cpp/src/cuda_distance.cu`, enable via `cmake -DCOLLKAL_ENABLE_CUDA=ON`) dispatched automatically from `collkal::Collection::search` for sealed segments
  - **Python 3 GPU**: Lazy runtime detection (`python/collkal/gpu.py`) supporting **PyTorch CUDA**, **Apple Silicon Metal (MPS)**, **CuPy**, vectorized **NumPy CPU**, and pure-Python fallback

## Requirements

- **Python**: Python 3.10+ (uses standard library `zlib`, `struct`, `json`, `os.fsync` — zero third-party pip dependencies)
- **C++**: C++20 compiler (`g++` 11+ or `clang++` 14+) and optional **CMake** 3.16+ (CRC-32 is built into `<collkal/collkal.hpp>` with zero external headers required)
- **Full-Stack Web Workbench (optional)**: Node.js 20+ for the Express + Vite server (`npm run dev`)

```bash
# macOS (Homebrew toolchain, if not using Apple Clang)
brew install python cmake

# Ubuntu / Debian
sudo apt-get update && sudo apt-get install -y g++ cmake python3
```

## Build & test

Checks are **separate** so CI and local commits stay fast and modular.

| Script | What |
| --- | --- |
| `./scripts/test.sh` | **Unit tests only** (C++20 `CollkalTests` + Python `unittest`). **Required before every commit.** |
| `./scripts/build.sh` | C++20 header/library build & Python bytecode compile (debug). `--release` builds with `-O3 -DNDEBUG`. Does **not** run examples. |
| `./scripts/example.sh` | Sample C++20 & Python 3 QuickStart executables (`CollkalExample` and `python/examples/quickstart.py`). |
| `./scripts/check.sh` | Local convenience: build `--release`, then tests, then examples (same three scripts, in order). |

```bash
./scripts/test.sh              # mandatory before commit
./scripts/build.sh --release   # library only 
./scripts/example.sh           # optional local / CI example job
```

### Continuous integration

Pull requests and pushes to `main` run [`.github/workflows/ci.yml`](.github/workflows/ci.yml) as **independent** jobs:

| Job | Runner | Script |
| --- | --- | --- |
| Build (macOS) | `macos-15` + Clang / Python 3.12 | `./scripts/build.sh --release` |
| Build (Linux) | `ubuntu-latest` + GCC / Python 3.12 | `./scripts/build.sh --release` |
| Test (Linux CPU) | `ubuntu-latest` + GCC / Python 3.12 | `./scripts/test.sh` |
| Test (macOS) | `macos-15` + Clang / Python 3.12 | `./scripts/test.sh` |
| Example (macOS / Linux) | same runners | `./scripts/example.sh` |
| **macOS (build + test)** | aggregator | Green if all macOS jobs succeeded |
| **Linux (build + test)** | aggregator | Green if all Linux jobs succeeded |
| **CI** | aggregator | Green if both OS aggregators succeeded |

Merge when required checks are green. Existing branch protection still uses **macOS (build + test)** and **Linux (build + test)**; those names are posted by the aggregators. You can later require only **CI**.

Unit tests are a commit gate locally, not only a merge gate.

#### GitHub: required checks for `main`

**Settings → Branches** (or **Rules → Rulesets**), require a PR, then require status checks:

- Keep (current): `macOS (build + test)` and `Linux (build + test)` — these now report again.
- Optional later: add `CI` and drop the two OS names so you only maintain one required check.

Check names appear in the picker after this workflow has run once.

## Example

Run both sample programs directly with `./scripts/example.sh`, or invoke each runtime individually.

### Python 3 QuickStart

```bash
python3 python/examples/quickstart.py
```

Source: [`python/examples/quickstart.py`](python/examples/quickstart.py) (package root: [`python/collkal`](python/collkal)).

```python
from pathlib import Path
import tempfile
from collkal import CollkalDatabase, Point

# {root} — directory that will hold DB_META.json, CATALOG.json, collections/
root = Path(tempfile.gettempdir()) / "Collkal-Py-Example-DB"

db = CollkalDatabase(root, durability="strict")

documents = db.create_collection(
    "documents",
    dimension=3,
    metric="cosine",
    normalize_vectors=True,
)

documents.upsert([
    Point(id="intro", vector=[1.0, 0.0, 0.0], payload={"title": "Introduction"}),
    Point(id="guide", vector=[0.9, 0.1, 0.0], payload={"title": "User Guide"}),
    Point(id="api",   vector=[0.0, 1.0, 0.0], payload={"title": "API Reference"}),
])

results = documents.search(vector=[1.0, 0.05, 0.0], k=2, with_payload=True)
for hit in results:
    print(hit.id, hit.distance, hit.payload)

db.close()

# Reopen the same root: collection list/config and points reload from disk (WAL).
again = CollkalDatabase(root)
print(again.list_collections())
reopened = again.collection("documents")
print(reopened.count())  # 3
again.close()
```

### C++20 QuickStart

```bash
g++ -std=c++20 -O2 -Icpp/include cpp/examples/quickstart.cpp -o /tmp/CollkalExample
/tmp/CollkalExample
```

Source: [`cpp/examples/quickstart.cpp`](cpp/examples/quickstart.cpp) (header: [`cpp/include/collkal/collkal.hpp`](cpp/include/collkal/collkal.hpp), CMake: [`cpp/CMakeLists.txt`](cpp/CMakeLists.txt)).

```cpp
#include <collkal/collkal.hpp>
#include <filesystem>
#include <iostream>

int main() {
    // {root} — directory that will hold DB_META.json, CATALOG.json, collections/
    auto root = std::filesystem::temp_directory_path() / "Collkal-Cpp-Example-DB";

    auto db = collkal::Database::open(
        root,
        collkal::DatabaseConfig{collkal::DurabilityLevel::Strict}
    );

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

    auto results = documents->search(
        collkal::SearchRequest{{1.0f, 0.05f, 0.0f}, 2, true, false}
    );
    for (const auto& hit : results) {
        std::cout << hit.id << " " << hit.distance << "\n";
    }

    db->close();

    // Reopen the same root: collection list/config and points reload from disk (WAL).
    auto again = collkal::Database::open(root);
    auto reopened = again->collection("documents");
    std::cout << reopened->count() << "\n"; // 3
    again->close();
}
```

On disk after the first run (before `seal()`):

```
{root}/
  DB_META.json
  CATALOG.json
  collections/
    documents/
      COLL_META.json
      wal/
        wal.log
```

## Full-Stack Web Workbench (Node.js + React)

Start the live REST API server and interactive React workbench on port `3000`:

```bash
npm install
npm run dev
```

The workbench includes 100% local **hybrid vector + BM25 search (RRF)**, an **interactive HNSW graph & layer visualizer**, **bulk JSON/CSV/Markdown import with document chunking**, **collection snapshot export & restore**, **dark mode**, and a **mobile-responsive navigation drawer**.

## Notes

| Topic | Behavior |
| --- | --- |
| Index types | Both `flat` and `hnsw` are supported in C++20, Python 3, and Node.js (persisted in `COLL_META.json`). |
| Distance | Always **smaller = closer** (inner product is negated for ranking). |
| Filters | Metadata filters (`eq`, `neq`, `gt`, `gte`, `lt`, `lte`, `contains`, `in` with `AND`/`OR`) are supported in C++20, Python 3, and Node.js. |
| Compaction | `compact()` merges sealed segments and drops tombstones in C++20, Python 3, and Node.js. |
| Path | `CollkalDatabase(root)` (Python) and `collkal::Database::open(root)` (C++) use that directory as the DB root for catalog meta. |
| Import | Use `from collkal import CollkalDatabase, CollkalClient` in Python and `#include <collkal/collkal.hpp>` in C++20. |

## License

See [LICENSE](LICENSE).
