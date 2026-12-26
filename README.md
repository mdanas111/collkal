# Collkal

Collkal library for in-process vector storage and nearest-neighbor search.

Collections hold dense vectors with optional metadata. Search returns the closest
points under a chosen distance metric. The library is designed for embedding use
in **Python**, **C++**, and full-stack Node.js / TypeScript applications.

## Status

- Multi-collection `Database` API:
  - **C++20** (`collkal::Database`): **exact (`flat`)** and **HNSW** approximate search (Algorithm 4 heuristic neighbor selection with `keepPrunedConnections=true`; graph is held in memory and rebuilt on open)
  - **Python 3** (`CollkalDatabase`): **exact (`flat`)** search (`HNSW` is available in the **Workbench** engine `python/collkal/workbench.py` and in the C++20 engine, with standalone modules under `python/collkal/` wired into the Lab tab)
  - **Legacy TypeScript** (`src/engine/`): `NodeCollkalDatabase` remains in the repository as an unused legacy module; the active browser workbench routes `/api/*` through `server.ts` to the Python workbench backend
- Metrics: Euclidean (L2 / L2²), inner product (negated so smaller = closer), cosine
- Optional on-disk root when you open with a directory path:
  catalog metadata (`DB_META.json`, `CATALOG.json`, `collections/<name>/COLL_META.json`)
  plus per-collection **append-only WAL** (`wal/wal.log`) so upserts/deletes survive reopen
- **Cross-engine format isolation**: C++20 and Python 3 use distinct on-disk formats and fail closed (`incompatibleFormat`) rather than truncating or modifying files written by the other engine:
  - C++20: `engineFormat: "cpp-tsv-v1"` with escaped TSV WAL lines and `VECTORS.bin` / `IDS.bin` / `PAYLOAD.bin` / `TOMBSTONES.bin`
  - Python 3: `engineFormat: "python-json-v1"` with canonical JSON-lines WAL and `VECTORS.bin` / `IDS.json` / `PAYLOAD.json` / `TOMBSTONES.json`
- **Durability levels** (`relaxed` / `balanced` default / `strict`): control when the append-only WAL is fsynced; `checkpoint()` and clean `close()` fsync for all levels
- **Concurrency & locking**: Advisory exclusive file lock (`.collkal.lock` via `flock`) rejects a second writer on the same directory (`locked`) until the first calls `close()`. C++20 `Collection` and `Database` also guard internal state with `std::shared_mutex` / `std::mutex`.
- **Seal & Auto-seal**: `checkpoint()` / `seal()` / `mutable_segment_max_points` (default `10000`) flush the mutable overlay to a new sealed segment, fsync files and parent directories, atomically append it to `MANIFEST.json`, and atomically replace/clear the WAL
- **Validation & Integrity**: Non-finite (`NaN`/`Inf`) vector entries are rejected on upsert and search. Checksums (IEEE CRC-32) are verified on load/replay for `VECTORS.bin`, IDs, payloads, tombstones, and WAL records; any checksum mismatch fails closed (`corrupted`)
- **Search & Compaction**: Search merges top-k across sealed segments + the mutable overlay (last write wins; tombstones hide deleted sealed ids); `compact()` merges sealed segments and strips tombstones in C++20 and Python 3
- **Recovery** on open: torn WAL tails are truncated atomically (only for recognized engine-format logs); segment directories not listed in `MANIFEST.json` are ignored and removed; leftover `*.tmp` publish files are discarded
- **GPU Acceleration** (optional, with automatic CPU fallback):
  - **Browser WebGPU**: WGSL compute shaders (`src/engine/gpu.ts`) for `l2`, `l2Squared`, `innerProduct`, and `cosine` batch distance scans in the Benchmark workbench
  - **C++20 CUDA**: Optional NVIDIA CUDA kernel (`cpp/src/cuda_distance.cu`, enable via `cmake -DCOLLKAL_ENABLE_CUDA=ON`) dispatched automatically from `collkal::Collection::search` for sealed segments
  - **Python 3 GPU**: Lazy runtime detection (`python/collkal/gpu.py`) supporting **PyTorch CUDA**, **Apple Silicon Metal (MPS)**, **CuPy**, vectorized **NumPy CPU**, and pure-Python fallback

## Requirements

- **Python**: Python 3.10+ (uses standard library `zlib`, `struct`, `json`, `fcntl`, `os.fsync` — zero third-party pip dependencies)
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
| `./scripts/test.sh` | **Unit tests only** (C++20 `CollkalTests` suite + `collkal_cli gpu` + Python `unittest`). **Required before every commit.** |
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
| Test (Linux ASan/UBSan) | `ubuntu-latest` + GCC | `g++ -fsanitize=address,undefined` on `CollkalTests` |
| Test (macOS) | `macos-15` + Clang / Python 3.12 | `./scripts/test.sh` |
| Web (TypeScript + Vite) | `ubuntu-latest` + Node.js 22 | `npm ci`, `npm run lint`, `npm run build` |
| Example (macOS / Linux) | same runners | `./scripts/example.sh` |
| **macOS (build + test)** | aggregator | Green if all macOS jobs succeeded |
| **Linux (build + test)** | aggregator | Green if all Linux jobs succeeded |
| **CI** | aggregator | Green if all aggregators and web check succeeded |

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
  .collkal.lock
  DB_META.json
  CATALOG.json
  collections/
    documents/
      COLL_META.json
      wal/
        wal.log
```

## Full-Stack Web Workbench (Node.js + React)

Start the live REST API proxy and interactive React workbench on `127.0.0.1:3000`:

```bash
npm install
npm run dev
```

Security defaults:
- Binds to `127.0.0.1` by default (override via `COLLKAL_HOST` in `.env.example`).
- The Express proxy generates a per-process internal token (`COLLKAL_WORKBENCH_TOKEN`) when spawning the Python workbench backend.
- Optional bearer token auth for external API callers via `COLLKAL_API_TOKEN`.
- Mutating requests enforce same-origin `Origin` vs `Host` (`403`) and `Content-Type: application/json` (`415`).
- `/api/state` omits raw on-disk file contents and reports safe metadata summaries.

The workbench includes 100% local **hybrid vector + BM25 search (RRF)**, an **interactive HNSW graph & layer visualizer**, a **Lab tab** (Pareto recall/latency tuner, compression codec comparator, anomaly inspector, query planner explain/cache view, and collection version history/rollback), **bulk JSON/CSV/Markdown import with document chunking**, **collection snapshot export & restore**, **dark mode**, and a **mobile-responsive navigation drawer**.

## Notes

| Topic | Behavior |
| --- | --- |
| Index types | C++20 `collkal::Database` and Python `WorkbenchDatabase` support `flat` and `hnsw` (in-memory HNSW rebuilt on open). Core Python `CollkalDatabase` performs exact (`flat`) search. |
| Distance | Always **smaller = closer** (inner product is negated for ranking). |
| Filters | Metadata filters (`eq`, `neq`, `gt`, `gte`, `lt`, `lte`, `contains`, `in` with `AND`/`OR`) are supported in C++20, Python 3, and legacy `src/engine/`. |
| Compaction | `compact()` merges sealed segments and drops tombstones in C++20 and Python 3. |
| Format compatibility | C++ (`cpp-tsv-v1`) and Python (`python-json-v1`) segment/WAL formats differ; opening a directory from the other engine fails closed with `incompatibleFormat`. |
| Locking | Exclusive advisory `flock` (`.collkal.lock`) prevents two concurrent writers on the same directory; `close()` fsyncs and releases the lock. |
| Auto-seal | Collections automatically seal the mutable segment when reaching `mutable_segment_max_points` (default `10000`). |
| Ancillary modules | Additional experimental Python modules (quantization, anomaly detection, query planner, versioning, etc.) live alongside the core engine and are exposed through the workbench **Lab** tab. |
| Path | `CollkalDatabase(root)` (Python) and `collkal::Database::open(root)` (C++) use that directory as the DB root for catalog meta. |
| Import | Use `from collkal import CollkalDatabase, CollkalClient` in Python and `#include <collkal/collkal.hpp>` in C++20. |

## License

See [LICENSE](LICENSE).
