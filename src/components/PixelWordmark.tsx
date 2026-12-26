import { useCallback, useEffect, useRef, useState } from 'react';
import { EyeOff, RotateCcw } from 'lucide-react';

interface PixelWordmarkProps {
  variant?: 'compact' | 'showcase';
  darkMode?: boolean;
  className?: string;
  onClick?: () => void;
  onDismiss?: () => void;
}

interface GlyphPixel {
  gx: number;
  gy: number;
  // Staggered assemble origin
  startX: number;
  startY: number;
  // Live spring displacement from pointer interaction
  dx: number;
  dy: number;
  vx: number;
  vy: number;
  delay: number;
  seed: number;
}

// Hand-tuned 9-row pixel bitmap for the lowercase-authentic "Collkal" wordmark.
const WORDMARK_GLYPHS: Record<string, string[]> = {
  C: [
    '.####.',
    '##..##',
    '##....',
    '##....',
    '##....',
    '##....',
    '##....',
    '##..##',
    '.####.',
  ],
  o: [
    '......',
    '......',
    '.####.',
    '##..##',
    '##..##',
    '##..##',
    '##..##',
    '##..##',
    '.####.',
  ],
  l: [
    '##.',
    '##.',
    '##.',
    '##.',
    '##.',
    '##.',
    '##.',
    '##.',
    '.##',
  ],
  k: [
    '##....',
    '##....',
    '##..##',
    '##.##.',
    '####..',
    '####..',
    '##.##.',
    '##..##',
    '##..##',
  ],
  a: [
    '......',
    '......',
    '.####.',
    '....##',
    '.#####',
    '##..##',
    '##..##',
    '##.###',
    '.###.#',
  ],
};

const WORDMARK_TEXT = 'Collkal';
const WORDMARK_TAGLINE = 'An In-Process Vector Search Engine with a Browser Workbench.';
const GLYPH_ROWS = 9;
const GLYPH_GAP = 1;

function buildWordmarkGrid(): { pixels: GlyphPixel[]; cols: number; rows: number } {
  const pixels: GlyphPixel[] = [];
  let cursorX = 0;

  for (let i = 0; i < WORDMARK_TEXT.length; i++) {
    const ch = WORDMARK_TEXT[i];
    const rows = WORDMARK_GLYPHS[ch];
    if (!rows) continue;
    const width = rows[0].length;

    for (let gy = 0; gy < rows.length; gy++) {
      for (let gx = 0; gx < width; gx++) {
        if (rows[gy][gx] === '#') {
          const absX = cursorX + gx;
          // Deterministic pseudo-random scatter per pixel
          const h1 = Math.sin(absX * 127.1 + gy * 311.7) * 43758.5453;
          const h2 = Math.sin(absX * 269.5 + gy * 183.3) * 43758.5453;
          const r1 = h1 - Math.floor(h1);
          const r2 = h2 - Math.floor(h2);
          pixels.push({
            gx: absX,
            gy,
            startX: (r1 - 0.5) * 14,
            startY: (r2 - 0.5) * 12 - 2,
            dx: 0,
            dy: 0,
            vx: 0,
            vy: 0,
            delay: absX * 0.018 + gy * 0.012 + r1 * 0.08,
            seed: r1,
          });
        }
      }
    }
    cursorX += width + (i < WORDMARK_TEXT.length - 1 ? GLYPH_GAP : 0);
  }

  return { pixels, cols: cursorX, rows: GLYPH_ROWS };
}

// Primary brand palette: #155dfc (royal blue) blended with Teal (#0d9488 -> #14b8a6 -> #2dd4bf)
const PALETTE_STOPS: Array<[number, number, number]> = [
  [21, 93, 252], // #155dfc
  [18, 126, 214], // electric blue-teal bridge
  [13, 148, 136], // teal-600 #0d9488
  [20, 184, 166], // teal-500 #14b8a6
  [45, 212, 191], // teal-400 #2dd4bf
];

function sampleBrandColor(t: number, brighten = 0): string {
  const clamped = ((t % 1) + 1) % 1;
  // Mirror-loop the gradient so it flows seamlessly between #155dfc and teal
  const ping = clamped < 0.5 ? clamped * 2 : (1 - clamped) * 2;
  const scaled = ping * (PALETTE_STOPS.length - 1);
  const idx = Math.floor(scaled);
  const frac = scaled - idx;
  const c0 = PALETTE_STOPS[idx];
  const c1 = PALETTE_STOPS[Math.min(PALETTE_STOPS.length - 1, idx + 1)];

  const r = Math.round(Math.min(255, c0[0] + (c1[0] - c0[0]) * frac + brighten * (255 - c0[0])));
  const g = Math.round(Math.min(255, c0[1] + (c1[1] - c0[1]) * frac + brighten * (255 - c0[1])));
  const b = Math.round(Math.min(255, c0[2] + (c1[2] - c0[2]) * frac + brighten * (255 - c0[2])));
  return `rgb(${r}, ${g}, ${b})`;
}

function easeOutCubic(t: number): number {
  return 1 - Math.pow(1 - t, 3);
}

type AnimationStyle = 'wave' | 'shimmer' | 'pulse';

export function PixelWordmark({
  variant = 'showcase',
  darkMode = false,
  className = '',
  onClick,
  onDismiss,
}: PixelWordmarkProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const gridRef = useRef(buildWordmarkGrid());
  const startTimeRef = useRef<number>(0);
  const pointerRef = useRef<{ x: number; y: number; active: boolean }>({
    x: -9999,
    y: -9999,
    active: false,
  });
  const [styleMode, setStyleMode] = useState<AnimationStyle>('shimmer');
  const styleModeRef = useRef<AnimationStyle>('shimmer');
  const [typedCount, setTypedCount] = useState<number>(0);
  const [typeRun, setTypeRun] = useState<number>(0);

  useEffect(() => {
    styleModeRef.current = styleMode;
  }, [styleMode]);

  useEffect(() => {
    if (variant !== 'showcase') return;
    const reduced =
      typeof window !== 'undefined' &&
      window.matchMedia &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduced) {
      setTypedCount(WORDMARK_TAGLINE.length);
      return;
    }

    let delayId: number | null = null;
    let intervalId: number | null = null;
    let repeatId: number | null = null;

    const startTyping = (initialDelayMs: number) => {
      setTypedCount(0);
      let idx = 0;
      delayId = window.setTimeout(() => {
        intervalId = window.setInterval(() => {
          idx += 1;
          setTypedCount(idx);
          if (idx >= WORDMARK_TAGLINE.length) {
            if (intervalId !== null) {
              window.clearInterval(intervalId);
              intervalId = null;
            }
            repeatId = window.setTimeout(() => {
              startTyping(0);
            }, 15000);
          }
        }, 36);
      }, initialDelayMs);
    };

    startTyping(420);

    return () => {
      if (delayId !== null) window.clearTimeout(delayId);
      if (intervalId !== null) window.clearInterval(intervalId);
      if (repeatId !== null) window.clearTimeout(repeatId);
    };
  }, [variant, typeRun]);

  const replay = useCallback(() => {
    startTimeRef.current = performance.now();
    setTypeRun((n) => n + 1);
    for (const px of gridRef.current.pixels) {
      px.dx = 0;
      px.dy = 0;
      px.vx = 0;
      px.vy = 0;
    }
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!canvas || !container) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const reducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    let width = 0;
    let height = 0;
    let rafId = 0;
    startTimeRef.current = performance.now();

    const resize = () => {
      const rect = container.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      width = Math.max(1, Math.floor(rect.width));
      height = Math.max(1, Math.floor(rect.height));
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(container);

    const isCompact = variant === 'compact';

    const draw = (now: number) => {
      const elapsed = (now - startTimeRef.current) / 1000;
      const t = reducedMotion ? 2.5 : elapsed;
      const { pixels, cols, rows } = gridRef.current;

      ctx.clearRect(0, 0, width, height);

      const padX = isCompact ? 0 : Math.min(28, width * 0.04);
      const padY = isCompact ? 0 : 14;
      const availW = Math.max(10, width - padX * 2);
      const availH = Math.max(10, height - padY * 2);

      const cell = isCompact
        ? Math.min(availW / cols, availH / rows)
        : Math.max(4, Math.min(11, Math.floor(Math.min(availW / (cols + 2), availH / (rows + 2)))));

      const gap = isCompact ? Math.max(0.4, cell * 0.22) : Math.max(1, Math.round(cell * 0.22));
      const pxSize = Math.max(1.2, cell - gap);
      const wordW = cols * cell - gap;
      const wordH = rows * cell - gap;
      const originX = isCompact ? 0 : (width - wordW) / 2;
      const originY = isCompact ? (height - wordH) / 2 : (height - wordH) / 2;

      // Subtle background LED matrix dots for the showcase frame
      if (!isCompact) {
        const bgDotColor = darkMode
          ? 'rgba(148, 163, 184, 0.08)'
          : 'rgba(15, 23, 42, 0.055)';
        ctx.fillStyle = bgDotColor;
        const startCol = -Math.ceil(originX / cell);
        const endCol = Math.ceil((width - originX) / cell);
        const startRow = -Math.ceil(originY / cell);
        const endRow = Math.ceil((height - originY) / cell);
        const dotSize = Math.max(1.5, pxSize * 0.32);
        const dotOffset = (pxSize - dotSize) / 2;
        for (let r = startRow; r <= endRow; r++) {
          const y = originY + r * cell + dotOffset;
          if (y < 4 || y + dotSize > height - 4) continue;
          for (let c = startCol; c <= endCol; c++) {
            const x = originX + c * cell + dotOffset;
            if (x < 4 || x + dotSize > width - 4) continue;
            ctx.fillRect(x, y, dotSize, dotSize);
          }
        }
      }

      const pointer = pointerRef.current;
      const mode = styleModeRef.current;
      const assembleDuration = isCompact ? 0.55 : 0.72;
      const radius = Math.max(2, pxSize * 0.16);

      for (let i = 0; i < pixels.length; i++) {
        const p = pixels[i];
        const localProgress = reducedMotion
          ? 1
          : Math.max(0, Math.min(1, (t - p.delay) / assembleDuration));
        const ease = easeOutCubic(localProgress);

        const baseX = originX + p.gx * cell;
        const baseY = originY + p.gy * cell;

        // Ambient vertical motion in showcase mode
        let ambientY = 0;
        if (!reducedMotion && !isCompact && ease >= 0.99 && mode === 'wave') {
          ambientY = Math.sin(t * 2.6 - p.gx * 0.24 - p.gy * 0.15) * (cell * 0.16);
        }

        // Interactive pointer repulsion spring
        let targetDx = 0;
        let targetDy = 0;
        let proximity = 0;
        if (pointer.active && !reducedMotion) {
          const cx = baseX + pxSize / 2;
          const cy = baseY + pxSize / 2;
          const vx = cx - pointer.x;
          const vy = cy - pointer.y;
          const dist = Math.hypot(vx, vy);
          const influence = isCompact ? 34 : 76;
          if (dist < influence && dist > 0.001) {
            proximity = 1 - dist / influence;
            const force = proximity * proximity * (isCompact ? 4 : 11);
            targetDx = (vx / dist) * force;
            targetDy = (vy / dist) * force;
          }
        }

        p.vx += (targetDx - p.dx) * 0.22;
        p.vy += (targetDy - p.dy) * 0.22;
        p.vx *= 0.74;
        p.vy *= 0.74;
        p.dx += p.vx;
        p.dy += p.vy;

        const drawX = baseX + p.startX * cell * (1 - ease) + p.dx;
        const drawY = baseY + p.startY * cell * (1 - ease) + ambientY + p.dy;

        // Color flow blending #155dfc and teal across columns and time
        let colorPos = p.gx / cols + p.gy * 0.035;
        let brighten = proximity * 0.28;
        let scale = 0.35 + 0.65 * ease + proximity * 0.18;

        if (mode === 'wave') {
          colorPos -= t * 0.16;
          if (!isCompact) {
            const crest = Math.sin(t * 2.6 - p.gx * 0.24 - p.gy * 0.15);
            brighten += Math.max(0, crest) * 0.12;
          }
        } else if (mode === 'shimmer') {
          colorPos += Math.sin(t * 1.4 + p.seed * Math.PI * 2) * 0.22 - t * 0.09;
          const sparkle = Math.pow(Math.max(0, Math.sin(t * 4.2 + p.seed * 41.0)), 6);
          brighten += sparkle * 0.42;
        } else {
          // pulse
          colorPos -= t * 0.12;
          const breathe = 0.5 + 0.5 * Math.sin(t * 2.4 - (p.gx / cols) * Math.PI * 1.5);
          scale *= 0.86 + breathe * 0.22;
          brighten += breathe * 0.14;
        }

        const size = pxSize * scale;
        const drawOffset = (pxSize - size) / 2;

        ctx.globalAlpha = Math.min(1, 0.15 + ease * 0.85);
        ctx.fillStyle = sampleBrandColor(colorPos, brighten);

        if (!isCompact && size >= 4) {
          ctx.beginPath();
          ctx.roundRect(drawX + drawOffset, drawY + drawOffset, size, size, radius);
          ctx.fill();
        } else {
          ctx.fillRect(drawX + drawOffset, drawY + drawOffset, size, size);
        }
      }

      ctx.globalAlpha = 1;

      if (!reducedMotion) {
        rafId = requestAnimationFrame(draw);
      }
    };

    rafId = requestAnimationFrame(draw);

    return () => {
      cancelAnimationFrame(rafId);
      ro.disconnect();
    };
  }, [variant, darkMode]);

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    pointerRef.current = {
      x: e.clientX - rect.left,
      y: e.clientY - rect.top,
      active: true,
    };
  };

  const handlePointerLeave = () => {
    pointerRef.current.active = false;
  };

  if (variant === 'compact') {
    return (
      <div
        ref={containerRef}
        onClick={() => {
          replay();
          onClick?.();
        }}
        onPointerMove={handlePointerMove}
        onPointerLeave={handlePointerLeave}
        role="img"
        aria-label="Collkal"
        title="Collkal — click to replay pixel animation"
        className={`relative h-7 w-36 cursor-pointer select-none ${className}`}
      >
        <canvas ref={canvasRef} className="block h-full w-full" />
      </div>
    );
  }

  return (
    <section
      aria-label="Collkal animated wordmark"
      className={`relative overflow-hidden rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-950 ${className}`}
    >
      {/* Subtle #155dfc to teal atmospheric glow behind pixel stage */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0"
        style={{
          background: darkMode
            ? 'radial-gradient(60% 90% at 25% 50%, rgba(21, 93, 252, 0.16) 0%, transparent 70%), radial-gradient(55% 90% at 78% 50%, rgba(20, 184, 166, 0.16) 0%, transparent 70%)'
            : 'radial-gradient(55% 85% at 22% 50%, rgba(21, 93, 252, 0.08) 0%, transparent 70%), radial-gradient(55% 85% at 78% 50%, rgba(20, 184, 166, 0.09) 0%, transparent 70%)',
        }}
      />

      <div
        ref={containerRef}
        onClick={replay}
        onPointerMove={handlePointerMove}
        onPointerLeave={handlePointerLeave}
        role="img"
        aria-label="Collkal"
        title="Move cursor to scatter pixels or click to replay"
        className="relative h-24 sm:h-32 w-full cursor-crosshair select-none"
      >
        <canvas ref={canvasRef} className="block h-full w-full dark:bg-[#001EFF]" />
      </div>

      <p
        onClick={replay}
        aria-label={WORDMARK_TAGLINE}
        title="Click to replay"
        className="relative -mt-1 pb-4 px-4 dark:bg-[#001EFF] text-center font-turret text-[12px] font-medium tracking-[0.06em] text-slate-600 dark:text-slate-300 cursor-pointer select-none min-h-[34px]"
      >
        <span aria-hidden="true">{WORDMARK_TAGLINE.slice(0, typedCount)}</span>
        <span
          aria-hidden="true"
          className="ml-0.5 inline-block h-[11px] w-[2px] align-middle bg-gradient-to-b from-[#155dfc] to-teal-500 animate-caret-blink"
        />
      </p>

      <div className="hidden relative flex-wrap items-center justify-between gap-3 border-t border-slate-200/80 dark:border-slate-800/80 px-4 py-2 text-xs">
        <div className="flex items-center gap-2 text-slate-500 dark:text-slate-400">
          <span className="font-medium text-slate-900 dark:text-slate-100">Collkal</span>
          <span aria-hidden="true">·</span>
          <span className="font-mono tabular-nums text-[#155dfc] dark:text-[#60a5fa]">#155dfc</span>
          <span aria-hidden="true">·</span>
          <span className="font-medium text-teal-600 dark:text-teal-400">Teal</span>
        </div>

        <div className="flex items-center gap-2">
          <div
            role="group"
            aria-label="Animation style"
            className="flex items-center gap-0.5 rounded-md bg-slate-100 dark:bg-slate-900 p-0.5"
          >
            {(['wave', 'shimmer', 'pulse'] as const).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => setStyleMode(m)}
                className={`rounded px-2 py-1 text-[11px] font-medium capitalize transition-colors whitespace-nowrap shrink-0 ${
                  styleMode === m
                    ? 'bg-white dark:bg-slate-800 text-[#155dfc] dark:text-teal-300 shadow-xs'
                    : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-slate-100'
                }`}
              >
                {m}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={replay}
            className="inline-flex items-center gap-1 rounded-md border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 px-2.5 py-1 text-[11px] font-medium text-slate-700 dark:text-slate-200 hover:border-[#155dfc]/50 hover:text-[#155dfc] dark:hover:text-teal-300 transition-colors whitespace-nowrap shrink-0"
          >
            <RotateCcw className="h-3 w-3" />
            Replay
          </button>

          {onDismiss && (
            <button
              type="button"
              onClick={onDismiss}
              className="inline-flex items-center gap-1 px-1.5 py-1 text-[11px] font-medium text-slate-500 hover:text-slate-900 dark:hover:text-slate-100 transition-colors whitespace-nowrap shrink-0"
              aria-label="Hide wordmark banner"
              title="Hide banner (click sidebar logo to reopen)"
            >
              <EyeOff className="h-3 w-3" />
              Hide
            </button>
          )}
        </div>
      </div>
    </section>
  );
}
