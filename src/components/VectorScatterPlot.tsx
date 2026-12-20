import { useEffect, useMemo, useRef, useState } from 'react';
import { LivePointInspection, ScoredPoint } from '../shared/types';

interface VectorScatterPlotProps {
  points: LivePointInspection[];
  queryVector: number[] | null;
  results: ScoredPoint[];
  dimension: number;
}

interface ProjectedItem {
  id: string;
  x: number;
  y: number;
  source: string;
}

interface PlacedLabel {
  id: string;
  text: string;
  x: number;
  y: number;
  anchor: 'start' | 'end';
  tone: 'query' | 'hit' | 'muted';
}

/**
 * Projects vectors to 2D: uses exact (d0, d1) for <=3D collections and fast
 * deterministic 2-component PCA (power iteration) for higher dimensions so
 * normalized embeddings fill the plot cleanly instead of clumping near (0,0).
 */
function projectTo2D(
  points: LivePointInspection[],
  queryVector: number[] | null,
  dimension: number
): { items: ProjectedItem[]; query: { x: number; y: number } | null; mode: 'axes' | 'pca' } {
  if (dimension <= 3 || points.length < 3) {
    return {
      mode: 'axes',
      items: points.map((p) => ({
        id: p.id,
        x: p.vector[0] ?? 0,
        y: dimension > 1 ? (p.vector[1] ?? 0) : 0,
        source: p.source,
      })),
      query: queryVector
        ? { x: queryVector[0] ?? 0, y: dimension > 1 ? (queryVector[1] ?? 0) : 0 }
        : null,
    };
  }

  const n = points.length;
  const mean = new Float64Array(dimension);
  for (const p of points) {
    for (let d = 0; d < dimension; d++) {
      mean[d] += p.vector[d] ?? 0;
    }
  }
  for (let d = 0; d < dimension; d++) mean[d] /= n;

  const centered: Float64Array[] = points.map((p) => {
    const row = new Float64Array(dimension);
    for (let d = 0; d < dimension; d++) {
      row[d] = (p.vector[d] ?? 0) - mean[d];
    }
    return row;
  });

  const normalizeVec = (v: Float64Array): boolean => {
    let normSq = 0;
    for (let d = 0; d < dimension; d++) normSq += v[d] * v[d];
    if (normSq < 1e-12) return false;
    const inv = 1 / Math.sqrt(normSq);
    for (let d = 0; d < dimension; d++) v[d] *= inv;
    return true;
  };

  const powerIterate = (seedOffset: number, orthTo?: Float64Array): Float64Array => {
    const v = new Float64Array(dimension);
    for (let d = 0; d < dimension; d++) {
      v[d] = Math.sin((d + 1) * 1.7 + seedOffset * 3.1) + 0.5;
    }
    if (orthTo) {
      let proj = 0;
      for (let d = 0; d < dimension; d++) proj += v[d] * orthTo[d];
      for (let d = 0; d < dimension; d++) v[d] -= proj * orthTo[d];
    }
    normalizeVec(v);

    const next = new Float64Array(dimension);
    for (let iter = 0; iter < 18; iter++) {
      next.fill(0);
      for (let i = 0; i < n; i++) {
        const row = centered[i];
        let dot = 0;
        for (let d = 0; d < dimension; d++) dot += row[d] * v[d];
        for (let d = 0; d < dimension; d++) next[d] += dot * row[d];
      }
      if (orthTo) {
        let proj = 0;
        for (let d = 0; d < dimension; d++) proj += next[d] * orthTo[d];
        for (let d = 0; d < dimension; d++) next[d] -= proj * orthTo[d];
      }
      if (!normalizeVec(next)) break;
      v.set(next);
    }
    return v;
  };

  const pc1 = powerIterate(1);
  const pc2 = powerIterate(2, pc1);

  const projectVec = (vec: number[]) => {
    let x = 0;
    let y = 0;
    for (let d = 0; d < dimension; d++) {
      const c = (vec[d] ?? 0) - mean[d];
      x += c * pc1[d];
      y += c * pc2[d];
    }
    return { x, y };
  };

  return {
    mode: 'pca',
    items: points.map((p) => {
      const { x, y } = projectVec(p.vector);
      return { id: p.id, x, y, source: p.source };
    }),
    query: queryVector ? projectVec(queryVector) : null,
  };
}

function buildTicks(min: number, max: number, count = 4): number[] {
  const span = max - min;
  if (span <= 0) return [min];
  const step = span / count;
  return Array.from({ length: count + 1 }, (_, i) => min + i * step);
}

function formatTick(val: number): string {
  if (Math.abs(val) < 1e-4) return '0';
  if (Math.abs(val) >= 10) return val.toFixed(0);
  if (Math.abs(val) >= 1) return val.toFixed(1);
  return val.toFixed(2);
}

export function VectorScatterPlot({
  points,
  queryVector,
  results,
  dimension,
}: VectorScatterPlotProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [size, setSize] = useState({ width: 440, height: 300 });
  const [hoveredId, setHoveredId] = useState<string | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const update = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        setSize({
          width: Math.round(rect.width),
          height: Math.round(rect.height),
        });
      }
    };

    update();
    const observer = new ResizeObserver(update);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const hitMap = useMemo(() => {
    const map = new Map<string, { rank: number; distance: number }>();
    results.forEach((r, idx) => map.set(r.id, { rank: idx + 1, distance: r.distance }));
    return map;
  }, [results]);

  const projected = useMemo(
    () => projectTo2D(points, queryVector, dimension),
    [points, queryVector, dimension]
  );

  const margin = { top: 20, right: 20, bottom: 32, left: 46 };
  const plotW = Math.max(120, size.width - margin.left - margin.right);
  const plotH = Math.max(120, size.height - margin.top - margin.bottom);

  const layout = useMemo(() => {
    const allX = projected.items.map((p) => p.x);
    const allY = projected.items.map((p) => p.y);
    if (projected.query) {
      allX.push(projected.query.x);
      allY.push(projected.query.y);
    }

    let minX = allX.length > 0 ? Math.min(...allX) : -1;
    let maxX = allX.length > 0 ? Math.max(...allX) : 1;
    let minY = allY.length > 0 ? Math.min(...allY) : -1;
    let maxY = allY.length > 0 ? Math.max(...allY) : 1;

    const rawSpanX = maxX - minX;
    const rawSpanY = maxY - minY;
    const padX = rawSpanX < 1e-4 ? 0.5 : rawSpanX * 0.16;
    const padY = rawSpanY < 1e-4 ? 0.5 : rawSpanY * 0.16;
    minX -= padX;
    maxX += padX;
    minY -= padY;
    maxY += padY;

    const toSvgX = (x: number) => margin.left + ((x - minX) / (maxX - minX)) * plotW;
    const toSvgY = (y: number) => margin.top + plotH - ((y - minY) / (maxY - minY)) * plotH;

    const items = projected.items.map((pt) => ({
      ...pt,
      sx: toSvgX(pt.x),
      sy: toSvgY(pt.y),
    }));
    const query = projected.query
      ? { ...projected.query, sx: toSvgX(projected.query.x), sy: toSvgY(projected.query.y) }
      : null;

    // Greedy collision-free label placement inside plot bounds
    const occupied: Array<{ x1: number; y1: number; x2: number; y2: number }> = [];
    const labels: PlacedLabel[] = [];

    const tryPlaceLabel = (
      id: string,
      text: string,
      cx: number,
      cy: number,
      tone: 'query' | 'hit' | 'muted',
      force = false
    ) => {
      const approxW = Math.max(36, text.length * 6.4 + 6);
      const approxH = 14;
      const candidates: Array<{ x: number; y: number; anchor: 'start' | 'end' }> = [
        { x: cx + 9, y: cy - 7, anchor: 'start' },
        { x: cx - 9, y: cy - 7, anchor: 'end' },
        { x: cx + 9, y: cy + 14, anchor: 'start' },
        { x: cx - 9, y: cy + 14, anchor: 'end' },
      ];

      for (const cand of candidates) {
        const x1 = cand.anchor === 'start' ? cand.x : cand.x - approxW;
        const x2 = x1 + approxW;
        const y1 = cand.y - approxH + 3;
        const y2 = cand.y + 3;

        const outOfBounds =
          x1 < margin.left + 2 ||
          x2 > size.width - margin.right - 2 ||
          y1 < margin.top + 2 ||
          y2 > size.height - margin.bottom - 2;
        if (outOfBounds && !force) continue;

        const collides = occupied.some(
          (b) => !(x2 + 4 < b.x1 || x1 - 4 > b.x2 || y2 + 2 < b.y1 || y1 - 2 > b.y2)
        );
        if (collides && !force) continue;

        occupied.push({ x1, y1, x2, y2 });
        labels.push({
          id,
          text,
          x: Math.max(margin.left + 4, Math.min(size.width - margin.right - 4, cand.x)),
          y: Math.max(margin.top + 12, Math.min(size.height - margin.bottom - 4, cand.y)),
          anchor: cand.anchor,
          tone,
        });
        return;
      }
    };

    // Priority 1: Query label
    if (query) {
      tryPlaceLabel('__query__', 'query', query.sx, query.sy, 'query', true);
    }

    // Priority 2: Top-K hits in rank order
    const rankedItems = items
      .filter((pt) => hitMap.has(pt.id))
      .sort((a, b) => (hitMap.get(a.id)!.rank ?? 99) - (hitMap.get(b.id)!.rank ?? 99));

    for (const pt of rankedItems) {
      const rank = hitMap.get(pt.id)!.rank;
      const shortId = pt.id.length > 14 ? `${pt.id.slice(0, 12)}…` : pt.id;
      tryPlaceLabel(pt.id, `#${rank} ${shortId}`, pt.sx, pt.sy, 'hit');
    }

    // Priority 3: Remaining points only if few points and space permits
    if (items.length <= 10) {
      for (const pt of items) {
        if (hitMap.has(pt.id)) continue;
        const shortId = pt.id.length > 14 ? `${pt.id.slice(0, 12)}…` : pt.id;
        tryPlaceLabel(pt.id, shortId, pt.sx, pt.sy, 'muted');
      }
    }

    return {
      items,
      query,
      labels,
      origin: { sx: toSvgX(0), sy: toSvgY(0) },
      xTicks: buildTicks(minX, maxX, 4).map((val) => ({ val, pos: toSvgX(val) })),
      yTicks: buildTicks(minY, maxY, 4).map((val) => ({ val, pos: toSvgY(val) })),
    };
  }, [projected, plotW, plotH, size.width, size.height, margin.left, margin.right, margin.top, margin.bottom, hitMap]);

  const hoveredPoint = useMemo(
    () => (hoveredId ? layout.items.find((pt) => pt.id === hoveredId) ?? null : null),
    [hoveredId, layout.items]
  );

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-4">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">
            {projected.mode === 'pca'
              ? `2D PCA Projection (${dimension}D)`
              : `2D Projection (d0 vs ${dimension > 1 ? 'd1' : '0'})`}
          </h3>
          <p className="text-xs text-slate-500 mt-0.5">
            {projected.mode === 'pca'
              ? 'Top two principal variance components · hover points for details'
              : `Exact coordinate plane · hover points for details`}
          </p>
        </div>
        <div className="flex items-center gap-3 text-xs text-slate-500 whitespace-nowrap">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block w-2 h-2 rounded-full bg-blue-600" aria-hidden="true" />
            Top-K
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block w-2 h-2 rotate-45 bg-red-600" aria-hidden="true" />
            Query
          </span>
        </div>
      </div>

      {points.length === 0 ? (
        <div className="w-full aspect-[4/3] min-h-[260px] max-h-[360px] flex items-center justify-center text-xs text-slate-500 bg-slate-50 rounded border border-slate-100">
          Upsert vectors to visualize coordinate positions
        </div>
      ) : (
        <div
          ref={containerRef}
          className="relative w-full aspect-[4/3] min-h-[260px] max-h-[380px] bg-slate-50 rounded border border-slate-200/80 overflow-hidden"
        >
          <svg
            width={size.width}
            height={size.height}
            viewBox={`0 0 ${size.width} ${size.height}`}
            className="w-full h-full block select-none"
            role="img"
            aria-label="Responsive 2D scatter plot of collection vectors and query point"
          >
            {/* Subtle background gridlines */}
            {layout.xTicks.map((t, i) => (
              <g key={`xg-${i}`}>
                <line
                  x1={t.pos}
                  y1={margin.top}
                  x2={t.pos}
                  y2={size.height - margin.bottom}
                  stroke="#e2e8f0"
                  strokeWidth="1"
                  strokeDasharray={i === 0 || i === layout.xTicks.length - 1 ? undefined : '2 3'}
                />
                <text
                  x={t.pos}
                  y={size.height - 10}
                  textAnchor="middle"
                  className="fill-slate-400 text-[10px] font-mono tabular-nums"
                >
                  {formatTick(t.val)}
                </text>
              </g>
            ))}

            {layout.yTicks.map((t, i) => (
              <g key={`yg-${i}`}>
                <line
                  x1={margin.left}
                  y1={t.pos}
                  x2={size.width - margin.right}
                  y2={t.pos}
                  stroke="#e2e8f0"
                  strokeWidth="1"
                  strokeDasharray={i === 0 || i === layout.yTicks.length - 1 ? undefined : '2 3'}
                />
                <text
                  x={margin.left - 8}
                  y={t.pos + 3.5}
                  textAnchor="end"
                  className="fill-slate-400 text-[10px] font-mono tabular-nums"
                >
                  {formatTick(t.val)}
                </text>
              </g>
            ))}

            {/* Zero reference axes if inside viewport */}
            {layout.origin.sx > margin.left && layout.origin.sx < size.width - margin.right && (
              <line
                x1={layout.origin.sx}
                y1={margin.top}
                x2={layout.origin.sx}
                y2={size.height - margin.bottom}
                stroke="#cbd5e1"
                strokeWidth="1"
              />
            )}
            {layout.origin.sy > margin.top && layout.origin.sy < size.height - margin.bottom && (
              <line
                x1={margin.left}
                y1={layout.origin.sy}
                x2={size.width - margin.right}
                y2={layout.origin.sy}
                stroke="#cbd5e1"
                strokeWidth="1"
              />
            )}

            {/* Nearest-neighbor connector rays from query to Top-K hits */}
            {layout.query &&
              layout.items
                .filter((pt) => hitMap.has(pt.id))
                .map((pt) => {
                  const isHovered = hoveredId === pt.id;
                  return (
                    <line
                      key={`ray-${pt.id}`}
                      x1={layout.query!.sx}
                      y1={layout.query!.sy}
                      x2={pt.sx}
                      y2={pt.sy}
                      stroke={isHovered ? '#2563eb' : '#93c5fd'}
                      strokeWidth={isHovered ? 2 : 1.25}
                      strokeDasharray="4 3"
                    />
                  );
                })}

            {/* Non-hit points rendered beneath hits */}
            {layout.items
              .filter((pt) => !hitMap.has(pt.id))
              .map((pt) => {
                const isHovered = hoveredId === pt.id;
                return (
                  <g
                    key={pt.id}
                    onMouseEnter={() => setHoveredId(pt.id)}
                    onMouseLeave={() => setHoveredId(null)}
                    className="cursor-pointer"
                  >
                    <circle cx={pt.sx} cy={pt.sy} r={10} fill="transparent" />
                    <circle
                      cx={pt.sx}
                      cy={pt.sy}
                      r={isHovered ? 6 : 4}
                      fill={isHovered ? '#334155' : '#94a3b8'}
                      stroke="#ffffff"
                      strokeWidth="1.5"
                    />
                  </g>
                );
              })}

            {/* Top-K hit points */}
            {layout.items
              .filter((pt) => hitMap.has(pt.id))
              .map((pt) => {
                const isHovered = hoveredId === pt.id;
                return (
                  <g
                    key={pt.id}
                    onMouseEnter={() => setHoveredId(pt.id)}
                    onMouseLeave={() => setHoveredId(null)}
                    className="cursor-pointer"
                  >
                    <circle cx={pt.sx} cy={pt.sy} r={12} fill="transparent" />
                    <circle
                      cx={pt.sx}
                      cy={pt.sy}
                      r={isHovered ? 10 : 8.5}
                      fill="#2563eb"
                      fillOpacity={isHovered ? 0.2 : 0.12}
                    />
                    <circle
                      cx={pt.sx}
                      cy={pt.sy}
                      r={isHovered ? 6.5 : 5.25}
                      fill="#2563eb"
                      stroke="#ffffff"
                      strokeWidth="1.75"
                    />
                  </g>
                );
              })}

            {/* Query point diamond */}
            {layout.query && (
              <g>
                <circle
                  cx={layout.query.sx}
                  cy={layout.query.sy}
                  r={10}
                  fill="#dc2626"
                  fillOpacity={0.14}
                />
                <polygon
                  points={`${layout.query.sx},${layout.query.sy - 6.5} ${layout.query.sx + 6.5},${layout.query.sy} ${layout.query.sx},${layout.query.sy + 6.5} ${layout.query.sx - 6.5},${layout.query.sy}`}
                  fill="#dc2626"
                  stroke="#ffffff"
                  strokeWidth="1.5"
                />
              </g>
            )}

            {/* Collision-free placed labels with white halo for crisp readability */}
            {layout.labels.map((lbl) => (
              <text
                key={`lbl-${lbl.id}`}
                x={lbl.x}
                y={lbl.y}
                textAnchor={lbl.anchor}
                paintOrder="stroke"
                stroke="#f8fafc"
                strokeWidth="3.5"
                strokeLinejoin="round"
                className={`text-[10.5px] font-mono pointer-events-none ${
                  lbl.tone === 'query'
                    ? 'fill-red-700 font-semibold'
                    : lbl.tone === 'hit'
                      ? 'fill-slate-900 font-semibold'
                      : 'fill-slate-500'
                }`}
              >
                {lbl.text}
              </text>
            ))}
          </svg>

          {/* Floating clamped hover inspector */}
          {hoveredPoint && (
            <div
              className="pointer-events-none absolute top-2.5 right-2.5 max-w-[210px] px-2.5 py-2 bg-white/95 border border-slate-200 rounded-md shadow-xs text-[11px] font-mono text-slate-700 space-y-0.5"
            >
              <div className="font-semibold text-slate-900 truncate">{hoveredPoint.id}</div>
              {hitMap.has(hoveredPoint.id) && (
                <div className="text-blue-700 tabular-nums">
                  rank #{hitMap.get(hoveredPoint.id)!.rank} · dist{' '}
                  {hitMap.get(hoveredPoint.id)!.distance.toFixed(4)}
                </div>
              )}
              <div className="text-slate-500 tabular-nums">
                ({hoveredPoint.x.toFixed(3)}, {hoveredPoint.y.toFixed(3)}) · {hoveredPoint.source}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
