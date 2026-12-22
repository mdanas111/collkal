import { useEffect, useMemo, useState } from 'react';
import { Network, RefreshCw } from 'lucide-react';
import { collkalApi } from '../api';
import { HnswGraphNode, HnswGraphSnapshot } from '../shared/types';

interface HnswGraphPanelProps {
  collectionName: string;
  isHnsw: boolean;
  version: number;
  highlightIds?: Set<string>;
}

const LAYER_COLORS = [
  '#64748b', // L0
  '#2563eb', // L1
  '#7c3aed', // L2
  '#db2777', // L3
  '#d97706', // L4+
];

export function HnswGraphPanel({
  collectionName,
  isHnsw,
  version,
  highlightIds,
}: HnswGraphPanelProps) {
  const [graph, setGraph] = useState<HnswGraphSnapshot | null>(null);
  const [selectedLayer, setSelectedLayer] = useState<number | 'all'>('all');
  const [hoveredId, setHoveredId] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const loadGraph = async () => {
    if (!isHnsw) {
      setGraph(null);
      return;
    }
    setLoading(true);
    try {
      const snap = await collkalApi.getHnswGraph(collectionName, 120);
      setGraph(snap);
      setSelectedLayer((prev) =>
        prev === 'all' || prev <= snap.maxLevel ? prev : 'all'
      );
    } catch {
      setGraph(null);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadGraph();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [collectionName, isHnsw, version]);

  const nodeMap = useMemo(() => {
    const map = new Map<string, HnswGraphNode>();
    graph?.nodes.forEach((n) => map.set(n.id, n));
    return map;
  }, [graph]);

  const visibleNodes = useMemo(() => {
    if (!graph) return [];
    if (selectedLayer === 'all') return graph.nodes;
    return graph.nodes.filter((n) => n.level >= selectedLayer);
  }, [graph, selectedLayer]);

  const visibleEdges = useMemo(() => {
    if (!graph) return [];
    if (selectedLayer === 'all') return graph.edges;
    return graph.edges.filter((e) => e.layer === selectedLayer);
  }, [graph, selectedLayer]);

  const connectedToHovered = useMemo(() => {
    const set = new Set<string>();
    if (!hoveredId) return set;
    set.add(hoveredId);
    for (const edge of visibleEdges) {
      if (edge.from === hoveredId) set.add(edge.to);
      if (edge.to === hoveredId) set.add(edge.from);
    }
    return set;
  }, [hoveredId, visibleEdges]);

  const layers = useMemo(() => {
    if (!graph) return [];
    return Array.from({ length: graph.maxLevel + 1 }, (_, i) => i);
  }, [graph]);

  const W = 520;
  const H = 340;

  if (!isHnsw) {
    return (
      <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-6 text-center space-y-2">
        <Network className="w-7 h-7 text-slate-400 mx-auto" />
        <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
          Flat Exact Index Active
        </h3>
        <p className="text-xs text-slate-500 dark:text-slate-400">
          Create or select an <span className="font-mono">hnsw</span> collection to inspect multi-layer graph links, entry points, and neighbor hubs.
        </p>
      </div>
    );
  }

  return (
    <div className="bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden">
      <div className="px-4 py-3 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-2">
        <div className="min-w-0">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            HNSW Layer Graph
          </h3>
          {graph && (
            <p className="text-[11px] font-mono text-slate-500 dark:text-slate-400 tabular-nums">
              {visibleNodes.length} nodes · {visibleEdges.length} edges · M={graph.m} · levels={graph.maxLevel + 1}
            </p>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1">
          <button
            type="button"
            onClick={() => setSelectedLayer('all')}
            className={`px-2 py-0.5 text-[11px] font-mono rounded transition-colors ${
              selectedLayer === 'all'
                ? 'bg-blue-600 text-white'
                : 'bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-700'
            }`}
          >
            All
          </button>
          {layers.map((layer) => (
            <button
              key={layer}
              type="button"
              onClick={() => setSelectedLayer(layer)}
              className={`px-2 py-0.5 text-[11px] font-mono rounded transition-colors ${
                selectedLayer === layer
                  ? 'bg-blue-600 text-white'
                  : 'bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-700'
              }`}
            >
              L{layer}
            </button>
          ))}
          <button
            type="button"
            onClick={() => void loadGraph()}
            disabled={loading}
            aria-label="Refresh HNSW graph"
            className="p-1 text-slate-500 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
          </button>
        </div>
      </div>

      <div className="p-3 bg-slate-50/70 dark:bg-slate-950/60">
        {!graph || graph.nodes.length === 0 ? (
          <div className="h-[280px] flex items-center justify-center text-xs text-slate-500 dark:text-slate-400">
            {loading ? 'Loading graph snapshot...' : 'No nodes indexed in HNSW yet.'}
          </div>
        ) : (
          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="w-full h-auto block rounded border border-slate-200/80 dark:border-slate-800 bg-white dark:bg-slate-900"
            role="img"
            aria-label={`HNSW graph visualization for ${collectionName}`}
          >
            {/* Edges */}
            {visibleEdges.map((edge, idx) => {
              const a = nodeMap.get(edge.from);
              const b = nodeMap.get(edge.to);
              if (!a || !b) return null;
              const isFocus =
                hoveredId !== null && (edge.from === hoveredId || edge.to === hoveredId);
              const color = LAYER_COLORS[Math.min(edge.layer, LAYER_COLORS.length - 1)];
              return (
                <line
                  key={`${edge.layer}-${idx}`}
                  x1={a.x * W}
                  y1={a.y * H}
                  x2={b.x * W}
                  y2={b.y * H}
                  stroke={isFocus ? '#2563eb' : color}
                  strokeWidth={isFocus ? 2.2 : edge.layer > 0 ? 1.4 : 0.75}
                  strokeOpacity={
                    hoveredId === null
                      ? edge.layer > 0
                        ? 0.55
                        : 0.25
                      : isFocus
                        ? 0.9
                        : 0.08
                  }
                />
              );
            })}

            {/* Nodes */}
            {visibleNodes.map((node) => {
              const cx = node.x * W;
              const cy = node.y * H;
              const isHit = highlightIds?.has(node.id) ?? false;
              const isHovered = hoveredId === node.id;
              const isDim = hoveredId !== null && !connectedToHovered.has(node.id);
              const radius = node.isEntryPoint ? 8 : isHit ? 6.5 : 4.5 + Math.min(node.level, 3) * 1.1;
              const fill = node.isEntryPoint
                ? '#d97706'
                : isHit
                  ? '#10b981'
                  : LAYER_COLORS[Math.min(node.level, LAYER_COLORS.length - 1)];

              return (
                <g
                  key={node.id}
                  className="cursor-pointer"
                  onMouseEnter={() => setHoveredId(node.id)}
                  onMouseLeave={() => setHoveredId(null)}
                  opacity={isDim ? 0.25 : 1}
                >
                  <circle
                    cx={cx}
                    cy={cy}
                    r={radius}
                    fill={fill}
                    stroke={isHovered ? '#0f172a' : '#ffffff'}
                    strokeWidth={isHovered ? 2.2 : 1.2}
                  />
                  {(isHovered || node.isEntryPoint || visibleNodes.length <= 18) && (
                    <text
                      x={cx + radius + 4}
                      y={cy + 3.5}
                      fontSize="10"
                      fontFamily="JetBrains Mono, monospace"
                      className="fill-slate-700 dark:fill-slate-200 pointer-events-none"
                    >
                      {node.label.length > 18 ? `${node.label.slice(0, 17)}…` : node.label}
                    </text>
                  )}
                </g>
              );
            })}
          </svg>
        )}

        <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500 dark:text-slate-400">
          <div className="flex flex-wrap items-center gap-3">
            <span className="inline-flex items-center gap-1">
              <span className="w-2.5 h-2.5 rounded-full bg-amber-600 inline-block" />
              Entry point
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="w-2.5 h-2.5 rounded-full bg-emerald-500 inline-block" />
              Search hit
            </span>
            <span className="inline-flex items-center gap-1">
              <span className="w-2.5 h-2.5 rounded-full bg-blue-600 inline-block" />
              Upper layer hub
            </span>
          </div>
          {hoveredId && (
            <span className="font-mono text-slate-700 dark:text-slate-200">
              {hoveredId} (L{nodeMap.get(hoveredId)?.level ?? 0})
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
