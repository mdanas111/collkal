import { useState } from 'react';
import { Check, Copy, Play, RotateCcw } from 'lucide-react';
import { collkalApi } from '../api';
import { CollectionSnapshot } from '../shared/types';

interface ApiExplorerPanelProps {
  activeCollection: CollectionSnapshot | null;
}

type SdkLanguage = 'python' | 'cpp' | 'typescript' | 'go' | 'rust' | 'java' | 'curl';

export function ApiExplorerPanel({ activeCollection }: ApiExplorerPanelProps) {
  const [lines, setLines] = useState<string[]>([
    'Choose "Run C++20 QuickStart", "Run Python 3 QuickStart", or "Run Node.js QuickStart" to execute end-to-end binary VECTORS.bin sealing, CRC-32 verification, compaction, and WAL replay on disk.',
  ]);
  const [runningTarget, setRunningTarget] = useState<'python' | 'cpp' | 'node' | null>(null);
  const [activeLang, setActiveLang] = useState<SdkLanguage>('python');
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const origin = typeof window !== 'undefined' ? window.location.origin : 'http://localhost:3000';
  const collName = activeCollection?.name ?? 'knowledge-base';

  const sdkExamples: Record<
    SdkLanguage,
    { label: string; subtitle: string; blocks: Array<{ id: string; title: string; code: string }> }
  > = {
    python: {
      label: 'Python',
      subtitle: 'Embedded pure-Python engine (python/collkal/engine.py) & HTTP SDK (python/collkal/client.py)',
      blocks: [
        {
          id: 'py-embedded',
          title: 'Embedded Python Engine (In-Process Disk + CRC-32 + Compaction)',
          code: `from collkal import CollkalDatabase, Point, embed_text

db = CollkalDatabase("./.collkal-py", durability="strict")
coll = db.create_collection("articles", dimension=64, metric="cosine")

coll.upsert([
    Point(
        id="wal-notes",
        vector=embed_text("Write-ahead log crash recovery and CRC-32 checksums", 64),
        payload={"category": "storage", "year": 2026},
    ),
])

hits = coll.search(
    text="write ahead log crash recovery",
    k=3,
    metadata_filter={"combinator": "and", "conditions": [{"field": "category", "op": "eq", "value": "storage"}]},
)
coll.seal()
coll.compact()
db.close()`,
        },
        {
          id: 'py-http',
          title: 'Python HTTP Client (Connect to Live Collkal Server)',
          code: `from collkal import CollkalClient

client = CollkalClient("${origin}")
res = client.search(
    "${collName}",
    text="write ahead log crash recovery crc32",
    k=3,
    metadata_filter={"combinator": "and", "conditions": [{"field": "category", "op": "eq", "value": "storage"}]},
)
for hit in res["hits"]:
    print(hit["id"], round(hit["distance"], 5))`,
        },
      ],
    },
    cpp: {
      label: 'C++20',
      subtitle: 'Header-only C++20 Collkal engine (cpp/include/collkal/collkal.hpp) with inline IEEE CRC-32 & WAL durability',
      blocks: [
        {
          id: 'cpp-embedded',
          title: 'Embedded C++20 Engine (In-Process Disk + WAL + VECTORS.bin + CRC-32)',
          code: `#include <collkal/collkal.hpp>
#include <filesystem>
#include <iostream>

int main() {
    auto root = std::filesystem::temp_directory_path() / "Collkal-Cpp-DB";
    auto db = collkal::Database::open(root, collkal::DatabaseConfig{collkal::DurabilityLevel::Strict});

    db->create_collection(collkal::CollectionConfig{
        "documents", 3, collkal::DistanceMetric::Cosine, collkal::IndexConfig::Flat, true
    });

    auto docs = db->collection("documents");
    docs->upsert({
        {"intro", {1.0f, 0.0f, 0.0f}, {{"title", "Introduction"}}},
        {"guide", {0.9f, 0.1f, 0.0f}, {{"title", "User Guide"}}},
        {"api",   {0.0f, 1.0f, 0.0f}, {{"title", "API Reference"}}},
    });

    for (const auto& hit : docs->search({{1.0f, 0.05f, 0.0f}, 2, true, false})) {
        std::cout << hit.id << " dist=" << hit.distance << "\\n";
    }
    docs->seal();
    db->close();
}`,
        },
        {
          id: 'cpp-cmake',
          title: 'Compile & Run C++20 Binary (g++ or CMake)',
          code: `# Direct compile with g++ / clang++
g++ -std=c++20 -O2 -Icpp/include cpp/examples/quickstart.cpp -o CollkalExample
./CollkalExample

# Or via CMake + CTest
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build
ctest --test-dir cpp/build --output-on-failure`,
        },
      ],
    },
    typescript: {
      label: 'TypeScript / Node.js',
      subtitle: 'Native Node.js 22 full-stack fetch client targeting the live Collkal Express server',
      blocks: [
        {
          id: 'ts-search',
          title: 'Semantic Search & Metadata Filter',
          code: `const res = await fetch("${origin}/api/collections/${collName}/search", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    text: "segment compaction and tombstone reclamation",
    k: 3,
    withPayload: true,
    filter: {
      combinator: "and",
      conditions: [{ field: "category", op: "eq", value: "storage" }],
    },
  }),
});
const { hits, elapsedMs } = await res.json();
console.log({ elapsedMs, hits });`,
        },
        {
          id: 'ts-upsert',
          title: 'Upsert & Compact Collection',
          code: `await fetch("${origin}/api/collections/${collName}/upsert", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    points: [
      {
        id: "collkal-ts-1",
        text: "Collkal binary VECTORS.bin segments verified with IEEE CRC-32",
        payload: { title: "Collkal Storage", category: "storage", year: 2026 },
      },
    ],
  }),
});
await fetch("${origin}/api/collections/${collName}/compact", { method: "POST" });`,
        },
      ],
    },
    go: {
      label: 'Go',
      subtitle: 'Standard library net/http integration for Go backend microservices',
      blocks: [
        {
          id: 'go-search',
          title: 'Search Collkal Collection from Go',
          code: `package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
)

func main() {
	body, _ := json.Marshal(map[string]any{
		"text":        "write ahead log crash recovery",
		"k":           3,
		"withPayload": true,
	})
	resp, err := http.Post("${origin}/api/collections/${collName}/search", "application/json", bytes.NewReader(body))
	if err != nil {
		panic(err)
	}
	defer resp.Body.Close()
	out, _ := io.ReadAll(resp.Body)
	fmt.Println(string(out))
}`,
        },
      ],
    },
    rust: {
      label: 'Rust',
      subtitle: 'Async reqwest + serde_json client for Rust services',
      blocks: [
        {
          id: 'rust-search',
          title: 'Query Collkal from Rust',
          code: `use serde_json::json;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let client = reqwest::Client::new();
    let res: serde_json::Value = client
        .post("${origin}/api/collections/${collName}/search")
        .json(&json!({
            "text": "hnsw approximate nearest neighbor graph",
            "k": 3,
            "withPayload": true
        }))
        .send()
        .await?
        .json()
        .await?;

    println!("{}", serde_json::to_string_pretty(&res)?);
    Ok(())
}`,
        },
      ],
    },
    java: {
      label: 'Java',
      subtitle: 'JDK 11+ java.net.http.HttpClient integration for Spring & JVM services',
      blocks: [
        {
          id: 'java-search',
          title: 'Search Collkal from Java',
          code: `import java.net.URI;
import java.net.http.*;

var client = HttpClient.newHttpClient();
var payload = """
  {"text": "cosine and euclidean distance metrics", "k": 3, "withPayload": true}
  """;

var req = HttpRequest.newBuilder()
    .uri(URI.create("${origin}/api/collections/${collName}/search"))
    .header("Content-Type", "application/json")
    .POST(HttpRequest.BodyPublishers.ofString(payload))
    .build();

var res = client.send(req, HttpResponse.BodyHandlers.ofString());
System.out.println(res.body());`,
        },
      ],
    },
    curl: {
      label: 'cURL',
      subtitle: 'Direct shell commands against the live Collkal REST API on port 3000',
      blocks: [
        {
          id: 'curl-search',
          title: 'Semantic Search with Metadata Filter',
          code: `curl -X POST "${origin}/api/collections/${collName}/search" \\
  -H "Content-Type: application/json" \\
  -d '${JSON.stringify(
    {
      text: 'write ahead log crash recovery crc32',
      k: 3,
      withPayload: true,
      filter: {
        combinator: 'and',
        conditions: [{ field: 'category', op: 'eq', value: 'storage' }],
      },
    },
    null,
    2
  )}'`,
        },
        {
          id: 'curl-compact',
          title: 'Compact Sealed Segments',
          code: `curl -X POST "${origin}/api/collections/${collName}/compact"`,
        },
      ],
    },
  };

  const handleCopy = async (id: string, code: string) => {
    try {
      await navigator.clipboard.writeText(code);
      setCopiedId(id);
      setTimeout(() => setCopiedId(null), 1500);
    } catch {
      // Clipboard unavailable
    }
  };

  const runPythonQuickStart = async () => {
    setRunningTarget('python');
    try {
      const res = await collkalApi.runPythonQuickStart();
      setLines(res.lines);
    } catch (err) {
      setLines([`Python QuickStart Error: ${err instanceof Error ? err.message : String(err)}`]);
    } finally {
      setRunningTarget(null);
    }
  };

  const runCppQuickStart = async () => {
    setRunningTarget('cpp');
    try {
      const res = await collkalApi.runCppQuickStart();
      setLines(res.lines);
    } catch (err) {
      setLines([`C++20 QuickStart Error: ${err instanceof Error ? err.message : String(err)}`]);
    } finally {
      setRunningTarget(null);
    }
  };

  const runNodeQuickStart = async () => {
    setRunningTarget('node');
    try {
      const res = await collkalApi.runQuickStart();
      setLines(res.lines);
    } catch (err) {
      setLines([`Node.js QuickStart Error: ${err instanceof Error ? err.message : String(err)}`]);
    } finally {
      setRunningTarget(null);
    }
  };

  const langTabs: SdkLanguage[] = ['python', 'cpp', 'typescript', 'go', 'rust', 'java', 'curl'];
  const currentSdk = sdkExamples[activeLang];

  return (
    <div className="space-y-6">
      {/* Multi-Runtime QuickStart Runner (Python 3 + C++20 + Node.js) */}
      <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Live Runtime QuickStart (Python 3, C++20 &amp; Node.js)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Execute Collkal end-to-end on real disk files using the native C++20 engine (<span className="font-mono">cpp/include/collkal</span>), Python 3 engine (<span className="font-mono">python/collkal</span>), or Node.js runtime.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() =>
                setLines(['Output cleared. Click a QuickStart button above to run.'])
              }
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Clear
            </button>
            <button
              type="button"
              disabled={runningTarget !== null}
              onClick={() => void runNodeQuickStart()}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-900 bg-slate-100 border border-slate-300 rounded-md hover:bg-slate-200 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
            >
              <Play className="w-3.5 h-3.5" />
              {runningTarget === 'node' ? 'Running Node.js...' : 'Run Node.js QuickStart'}
            </button>
            <button
              type="button"
              disabled={runningTarget !== null}
              onClick={() => void runCppQuickStart()}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-900 bg-slate-100 border border-slate-300 rounded-md hover:bg-slate-200 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
            >
              <Play className="w-3.5 h-3.5" />
              {runningTarget === 'cpp' ? 'Compiling & Running C++20...' : 'Run C++20 QuickStart'}
            </button>
            <button
              type="button"
              disabled={runningTarget !== null}
              onClick={() => void runPythonQuickStart()}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium text-white bg-blue-600 rounded-md hover:bg-blue-700 disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
            >
              <Play className="w-3.5 h-3.5" />
              {runningTarget === 'python' ? 'Running Python 3...' : 'Run Python 3 QuickStart'}
            </button>
          </div>
        </div>

        <pre className="p-4 bg-slate-950 text-slate-100 rounded-md font-mono text-xs leading-relaxed overflow-x-auto min-h-[220px]">
          {lines.join('\n')}
        </pre>
      </div>

      {/* Multi-Language Full-Stack SDK Reference */}
      <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-4">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Full-Stack SDKs &amp; REST API Examples
            </h3>
            <p className="text-xs text-slate-500 mt-0.5">{currentSdk.subtitle}</p>
          </div>

          <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-md">
            {langTabs.map((lang) => (
              <button
                key={lang}
                type="button"
                onClick={() => setActiveLang(lang)}
                className={`px-3 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  activeLang === lang
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {sdkExamples[lang].label}
              </button>
            ))}
          </div>
        </div>

        <div className="divide-y divide-slate-200">
          {currentSdk.blocks.map((block) => (
            <div key={block.id} className="p-5 space-y-2.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-medium text-slate-800">{block.title}</span>
                <button
                  type="button"
                  onClick={() => void handleCopy(block.id, block.code)}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0"
                >
                  {copiedId === block.id ? (
                    <>
                      <Check className="w-3.5 h-3.5 text-emerald-600" />
                      Copied
                    </>
                  ) : (
                    <>
                      <Copy className="w-3.5 h-3.5" />
                      Copy
                    </>
                  )}
                </button>
              </div>
              <pre className="p-3.5 bg-slate-50 border border-slate-200 rounded-md font-mono text-xs text-slate-800 overflow-x-auto leading-relaxed">
                {block.code}
              </pre>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
