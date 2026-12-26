import { useEffect, useMemo, useRef, useState } from 'react';
import { Network, RefreshCw } from 'lucide-react';
import { collkalApi } from '../api';
import { HnswGraphNode, HnswGraphSnapshot } from '../shared/types';

interface HnswGraphPanelProps {
  collectionName: string;
  isHnsw: boolean;
  version: number;
  highlightIds?: Set<string>;
}

interface PlacedNode extends HnswGraphNode {
  cx: number;
  cy: number;
  radius: number;
}

interface PlacedLabel {
  id: string;
  text: string;
  x: number;
  y: number;
  boxX: number;
  boxY: number;
  boxW: number;
  boxH: number;
  anchor: 'start' | 'end';
  active: boolean;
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
  const [pinnedId, setPinnedId] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const containerRef = useRef<HTMLDivElement | null>(null);
  const [size, setSize] = useState<{ width: number; height: number }>({
    width: 480,
    height: 310,
  });

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const updateSize = () => {
      const rect = el.getBoundingClientRect();
      const nextW = Math.max(240, Math.round(rect.width));
      const nextH = Math.max(220, Math.round(rect.height));
      setSize((prev) =>
        prev.width === nextW && prev.height === nextH ? prev : { width: nextW, height: nextH }
      );
    };

    updateSize();
    const ro = new ResizeObserver(updateSize);
    ro.observe(el);
    return () => ro.disconnect();
  }, [isHnsw]);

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
      setPinnedId((prev) =>
        prev && snap.nodes.some((n) => n.id === prev) ? prev : null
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

  const activeId = hoveredId ?? pinnedId;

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

  const connectedToActive = useMemo(() => {
    const set = new Set<string>();
    if (!activeId) return set;
    set.add(activeId);
    for (const edge of visibleEdges) {
      if (edge.from === activeId) set.add(edge.to);
      if (edge.to === activeId) set.add(edge.from);
    }
    return set;
  }, [activeId, visibleEdges]);

  const layers = useMemo(() => {
    if (!graph) return [];
    return Array.from({ length: graph.maxLevel + 1 }, (_, i) => i);
  }, [graph]);

  const layout = useMemo(() => {
    const W = size.width;
    const H = size.height;
    const padX = Math.max(20, Math.min(34, W * 0.065));
    const padY = Math.max(20, Math.min(30, H * 0.085));
    const plotW = Math.max(1, W - padX * 2);
    const plotH = Math.max(1, H - padY * 2);

    const clamp01 = (v: number) => (Number.isFinite(v) ? Math.max(0, Math.min(1, v)) : 0.5);

    const placedNodes: PlacedNode[] = visibleNodes.map((node) => {
      const isHit = highlightIds?.has(node.id) ?? false;
      const radius = node.isEntryPoint
        ? 7.5
        : isHit
          ? 6
          : 4 + Math.min(node.level, 3) * 1.0;
      return {
        ...node,
        cx: padX + clamp01(node.x) * plotW,
        cy: padY + clamp01(node.y) * plotH,
        radius,
      };
    });

    const nodeLookup = new Map<string, PlacedNode>();
    for (const n of placedNodes) nodeLookup.set(n.id, n);

    // Collision-free, bounds-clamped label placement
    const maxChars = W < 360 ? 12 : W < 460 ? 15 : 18;
    const occupied: Array<{ x1: number; y1: number; x2: number; y2: number }> = [];
    const labels: PlacedLabel[] = [];

    const placeLabel = (node: PlacedNode, force: boolean, active: boolean) => {
      const rawText = node.label || node.id;
      const text = rawText.length > maxChars ? `${rawText.slice(0, maxChars - 1)}…` : rawText;
      const fontSize = W < 360 ? 9.5 : 10;
      const boxW = Math.max(28, text.length * (fontSize * 0.62) + 8);
      const boxH = 15;
      const gap = node.radius + 5;

      const candidates: Array<{ x: number; y: number; anchor: 'start' | 'end' }> = [
        { x: node.cx + gap, y: node.cy + 3.5, anchor: 'start' },
        { x: node.cx - gap, y: node.cy + 3.5, anchor: 'end' },
        { x: node.cx + gap, y: node.cy - node.radius - 4, anchor: 'start' },
        { x: node.cx - gap, y: node.cy - node.radius - 4, anchor: 'end' },
        { x: node.cx + gap, y: node.cy + node.radius + 11, anchor: 'start' },
        { x: node.cx - gap, y: node.cy + node.radius + 11, anchor: 'end' },
      ];

      const clampBox = (cand: { x: number; y: number; anchor: 'start' | 'end' }) => {
        const rawX1 = cand.anchor === 'start' ? cand.x : cand.x - boxW;
        const rawY1 = cand.y - boxH + 3.5;
        const x1 = Math.max(4, Math.min(W - boxW - 4, rawX1));
        const y1 = Math.max(4, Math.min(H - boxH - 4, rawY1));
        return {
          x1,
          y1,
          x2: x1 + boxW,
          y2: y1 + boxH,
          textX: cand.anchor === 'start' ? x1 + 4 : x1 + boxW - 4,
          textY: y1 + boxH - 4,
          anchor: cand.anchor,
        };
      };

      for (const cand of candidates) {
        const b = clampBox(cand);
        const collides = occupied.some(
          (o) => !(b.x2 + 3 < o.x1 || b.x1 - 3 > o.x2 || b.y2 + 2 < o.y1 || b.y1 - 2 > o.y2)
        );
        if (!collides || force) {
          // If non-forced label had to shift tightly against edge, still accept only if no collision
          if (collides && force) {
            occupied.push({ x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2 });
            labels.push({
              id: node.id,
              text,
              x: b.textX,
              y: b.textY,
              boxX: b.x1,
              boxY: b.y1,
              boxW,
              boxH,
              anchor: b.anchor,
              active,
            });
            return;
          }
          if (!collides) {
            occupied.push({ x1: b.x1, y1: b.y1, x2: b.x2, y2: b.y2 });
            labels.push({
              id: node.id,
              text,
              x: b.textX,
              y: b.textY,
              boxX: b.x1,
              boxY: b.y1,
              boxW,
              boxH,
              anchor: b.anchor,
              active,
            });
            return;
          }
        }
      }
    };

    // Priority 1: Active hovered/pinned node
    if (activeId) {
      const activeNode = nodeLookup.get(activeId);
      if (activeNode) placeLabel(activeNode, true, true);
    }

    // Priority 2: Entry point(s)
    for (const n of placedNodes) {
      if (n.isEntryPoint && n.id !== activeId) {
        placeLabel(n, true, false);
      }
    }

    // Priority 3: Other labels when graph is sparse enough
    if (placedNodes.length <= 18) {
      for (const n of placedNodes) {
        if (n.isEntryPoint || n.id === activeId) continue;
        placeLabel(n, false, false);
      }
    }

    return {
      W,
      H,
      padX,
      padY,
      placedNodes,
      nodeLookup,
      labels,
    };
  }, [visibleNodes, highlightIds, size, activeId]);

  const activeNode = activeId ? layout.nodeLookup.get(activeId) : undefined;
  const activeDegree = activeId ? Math.max(0, connectedToActive.size - 1) : 0;

  if (!isHnsw) {
    return (
      <div className="w-full min-w-0 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg p-6 text-center space-y-2">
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
    <div className="w-full min-w-0 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-800 rounded-lg overflow-hidden flex flex-col">
      <div className="px-3.5 sm:px-4 py-3 bg-slate-50 dark:bg-slate-800/70 border-b border-slate-200 dark:border-slate-800 flex flex-wrap items-center justify-between gap-2 min-w-0">
        <div className="min-w-0">
          <h3 className="text-sm font-semibold text-slate-900 dark:text-slate-100 truncate">
            HNSW Layer Graph
          </h3>
          {graph && (
            <p className="text-[11px] font-mono text-slate-500 dark:text-slate-400 tabular-nums truncate">
              {visibleNodes.length} nodes · {visibleEdges.length} edges · M={graph.m} · levels={graph.maxLevel + 1}
            </p>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1 max-w-full">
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

      <div className="p-3 bg-slate-50/70 dark:bg-slate-950/60 min-w-0 flex flex-col">
        <div
          ref={containerRef}
          className="relative w-full min-w-0 h-[250px] sm:h-[300px] xl:h-[340px] rounded border border-slate-200/80 dark:border-slate-800 bg-white dark:bg-slate-900 overflow-hidden"
        >
          {!graph || graph.nodes.length === 0 ? (
            <div className="w-full h-full flex items-center justify-center px-4 text-center text-xs text-slate-500 dark:text-slate-400">
              {loading ? 'Loading graph snapshot...' : 'No nodes indexed in HNSW yet.'}
            </div>
          ) : (
            <svg
              width="100%"
              height="100%"
              viewBox={`0 0 ${layout.W} ${layout.H}`}
              preserveAspectRatio="xMidYMid meet"
              className="block w-full h-full select-none"
              role="img"
              aria-label={`HNSW graph visualization for ${collectionName}`}
              onClick={(e) => {
                if (e.target === e.currentTarget) setPinnedId(null);
              }}
            >
              {/* Subtle inner frame grid */}
              <g className="pointer-events-none" opacity="0.45">
                {[0.25, 0.5, 0.75].map((t) => (
                  <line
                    key={`gx-${t}`}
                    x1={layout.padX + t * (layout.W - layout.padX * 2)}
                    y1={layout.padY}
                    x2={layout.padX + t * (layout.W - layout.padX * 2)}
                    y2={layout.H - layout.padY}
                    className="stroke-slate-200 dark:stroke-slate-800"
                    strokeDasharray="3 3"
                    strokeWidth="1"
                  />
                ))}
                {[0.25, 0.5, 0.75].map((t) => (
                  <line
                    key={`gy-${t}`}
                    x1={layout.padX}
                    y1={layout.padY + t * (layout.H - layout.padY * 2)}
                    x2={layout.W - layout.padX}
                    y2={layout.padY + t * (layout.H - layout.padY * 2)}
                    className="stroke-slate-200 dark:stroke-slate-800"
                    strokeDasharray="3 3"
                    strokeWidth="1"
                  />
                ))}
              </g>

              {/* Edges */}
              {visibleEdges.map((edge, idx) => {
                const a = layout.nodeLookup.get(edge.from);
                const b = layout.nodeLookup.get(edge.to);
                if (!a || !b) return null;
                const isFocus =
                  activeId !== null && (edge.from === activeId || edge.to === activeId);
                const color = LAYER_COLORS[Math.min(edge.layer, LAYER_COLORS.length - 1)];
                return (
                  <line
                    key={`${edge.layer}-${idx}`}
                    x1={a.cx}
                    y1={a.cy}
                    x2={b.cx}
                    y2={b.cy}
                    stroke={isFocus ? '#2563eb' : color}
                    strokeWidth={isFocus ? 2 : edge.layer > 0 ? 1.35 : 0.75}
                    strokeOpacity={
                      activeId === null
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
              {layout.placedNodes.map((node) => {
                const isHit = highlightIds?.has(node.id) ?? false;
                const isActive = activeId === node.id;
                const isDim = activeId !== null && !connectedToActive.has(node.id);
                const fill = node.isEntryPoint
                  ? '#d97706'
                  : isHit
                    ? '#10b981'
                    : LAYER_COLORS[Math.min(node.level, LAYER_COLORS.length - 1)];

                return (
                  <g
                    key={node.id}
                    className="cursor-pointer"
                    onPointerEnter={() => setHoveredId(node.id)}
                    onPointerLeave={() => setHoveredId(null)}
                    onClick={(e) => {
                      e.stopPropagation();
                      setPinnedId((prev) => (prev === node.id ? null : node.id));
                    }}
                    opacity={isDim ? 0.25 : 1}
                  >
                    {/* Generous hit target for touch/small screens */}
                    <circle cx={node.cx} cy={node.cy} r={Math.max(10, node.radius + 4)} fill="transparent" />
                    <circle
                      cx={node.cx}
                      cy={node.cy}
                      r={isActive ? node.radius + 1.5 : node.radius}
                      fill={fill}
                      stroke={isActive ? '#0f172a' : '#ffffff'}
                      strokeWidth={isActive ? 2.2 : 1.2}
                    />
                  </g>
                );
              })}

              {/* Labels rendered above all nodes, clamped inside SVG bounds */}
              {layout.labels.map((lbl) => (
                <g key={`lbl-${lbl.id}`} className="pointer-events-none">
                  {lbl.active && (
                    <rect
                      x={lbl.boxX}
                      y={lbl.boxY}
                      width={lbl.boxW}
                      height={lbl.boxH}
                      rx={3}
                      className="fill-white/90 dark:fill-slate-900/90 stroke-slate-300 dark:stroke-slate-700"
                      strokeWidth="0.75"
                    />
                  )}
                  <text
                    x={lbl.x}
                    y={lbl.y}
                    textAnchor={lbl.anchor}
                    fontSize={layout.W < 360 ? '9.5' : '10'}
                    fontFamily="JetBrains Mono, monospace"
                    fontWeight={lbl.active ? '600' : '400'}
                    className={
                      lbl.active
                        ? 'fill-slate-900 dark:fill-slate-100'
                        : 'fill-slate-700 dark:fill-slate-200'
                    }
                  >
                    {lbl.text}
                  </text>
                </g>
              ))}
            </svg>
          )}
        </div>

        <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-500 dark:text-slate-400 min-w-0">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <span className="inline-flex items-center gap-1 whitespace-nowrap">
              <span className="w-2.5 h-2.5 rounded-full bg-amber-600 inline-block shrink-0" />
              Entry point
            </span>
            <span className="inline-flex items-center gap-1 whitespace-nowrap">
              <span className="w-2.5 h-2.5 rounded-full bg-emerald-500 inline-block shrink-0" />
              Search hit
            </span>
            <span className="inline-flex items-center gap-1 whitespace-nowrap">
              <span className="w-2.5 h-2.5 rounded-full bg-blue-600 inline-block shrink-0" />
              Upper layer hub
            </span>
          </div>
          {activeNode && (
            <span className="font-mono text-slate-700 dark:text-slate-200 truncate max-w-full">
              {activeNode.id} (L{activeNode.level} · {activeDegree} link{activeDegree === 1 ? '' : 's'})
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
