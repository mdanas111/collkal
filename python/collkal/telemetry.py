"""Lightweight in-process telemetry: counters, latency histograms, and QPS meter.

Zero-dependency instrumentation designed for Collkal search/write paths with
JSON export and context-manager timing helpers.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class HistogramSnapshot:
    """Summary percentiles and bounds for a recorded latency histogram."""

    name: str
    count: int
    total: float
    mean: float
    min_value: float
    max_value: float
    p50: float
    p90: float
    p95: float
    p99: float


class LatencyHistogram:
    """Bounded reservoir latency histogram with exact sliding-window percentiles."""

    def __init__(self, name: str, max_samples: int = 4096) -> None:
        if max_samples <= 0:
            raise ValueError("max_samples must be positive")
        self.name = name
        self._max_samples = max_samples
        self._samples: deque[float] = deque(maxlen=max_samples)
        self._count = 0
        self._total = 0.0
        self._min = math.inf
        self._max = -math.inf
        self._lock = threading.Lock()

    def observe(self, value: float) -> None:
        """Record a single non-negative latency observation (e.g., milliseconds)."""
        val = float(value)
        with self._lock:
            self._samples.append(val)
            self._count += 1
            self._total += val
            if val < self._min:
                self._min = val
            if val > self._max:
                self._max = val

    def snapshot(self) -> HistogramSnapshot:
        """Return summary statistics over recorded observations."""
        with self._lock:
            count = self._count
            total = self._total
            min_v = 0.0 if count == 0 else self._min
            max_v = 0.0 if count == 0 else self._max
            vals = sorted(self._samples)

        def _pct(p: float) -> float:
            if not vals:
                return 0.0
            idx = (p / 100.0) * (len(vals) - 1)
            lo = math.floor(idx)
            hi = math.ceil(idx)
            if lo == hi:
                return vals[lo]
            frac = idx - lo
            return vals[lo] * (1.0 - frac) + vals[hi] * frac

        return HistogramSnapshot(
            name=self.name,
            count=count,
            total=total,
            mean=(total / count) if count else 0.0,
            min_value=min_v,
            max_value=max_v,
            p50=_pct(50.0),
            p90=_pct(90.0),
            p95=_pct(95.0),
            p99=_pct(99.0),
        )

    def reset(self) -> None:
        with self._lock:
            self._samples.clear()
            self._count = 0
            self._total = 0.0
            self._min = math.inf
            self._max = -math.inf


class SlidingWindowRateMeter:
    """Thread-safe queries-per-second meter over a rolling time window."""

    def __init__(
        self,
        window_seconds: float = 60.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if window_seconds <= 0.0:
            raise ValueError("window_seconds must be positive")
        self._window = window_seconds
        self._clock = clock or time.monotonic
        self._events: deque[float] = deque()
        self._lock = threading.Lock()

    def mark(self, count: int = 1) -> None:
        now = self._clock()
        with self._lock:
            for _ in range(max(0, count)):
                self._events.append(now)
            self._evict_locked(now)

    def rate(self) -> float:
        """Return events per second across the configured rolling window."""
        now = self._clock()
        with self._lock:
            self._evict_locked(now)
            return len(self._events) / self._window

    def count_in_window(self) -> int:
        now = self._clock()
        with self._lock:
            self._evict_locked(now)
            return len(self._events)

    def _evict_locked(self, now: float) -> None:
        cutoff = now - self._window
        while self._events and self._events[0] < cutoff:
            self._events.popleft()


class _TimerContext:
    def __init__(self, histogram: LatencyHistogram, meter: SlidingWindowRateMeter | None = None) -> None:
        self._histogram = histogram
        self._meter = meter
        self._start = 0.0

    def __enter__(self) -> "_TimerContext":
        self._start = time.perf_counter()
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        elapsed_ms = (time.perf_counter() - self._start) * 1000.0
        self._histogram.observe(elapsed_ms)
        if self._meter is not None:
            self._meter.mark(1)


class MetricsRegistry:
    """Named collection of counters, gauges, latency histograms, and QPS meters."""

    def __init__(self, clock: Callable[[], float] | None = None) -> None:
        self._clock = clock or time.monotonic
        self._counters: dict[str, int] = {}
        self._gauges: dict[str, float] = {}
        self._histograms: dict[str, LatencyHistogram] = {}
        self._meters: dict[str, SlidingWindowRateMeter] = {}
        self._lock = threading.Lock()

    def inc(self, name: str, delta: int = 1) -> int:
        with self._lock:
            updated = self._counters.get(name, 0) + delta
            self._counters[name] = updated
            return updated

    def set_gauge(self, name: str, value: float) -> None:
        with self._lock:
            self._gauges[name] = float(value)

    def histogram(self, name: str, max_samples: int = 4096) -> LatencyHistogram:
        with self._lock:
            hist = self._histograms.get(name)
            if hist is None:
                hist = LatencyHistogram(name, max_samples=max_samples)
                self._histograms[name] = hist
            return hist

    def meter(self, name: str, window_seconds: float = 60.0) -> SlidingWindowRateMeter:
        with self._lock:
            m = self._meters.get(name)
            if m is None:
                m = SlidingWindowRateMeter(window_seconds=window_seconds, clock=self._clock)
                self._meters[name] = m
            return m

    def time_op(self, name: str, *, track_rate: bool = True) -> _TimerContext:
        hist = self.histogram(name)
        m = self.meter(name) if track_rate else None
        return _TimerContext(hist, m)

    def snapshot(self) -> dict[str, object]:
        """Export every counter, gauge, histogram, and rate meter as a dict."""
        with self._lock:
            counters = dict(self._counters)
            gauges = dict(self._gauges)
            hist_list = list(self._histograms.items())
            meter_list = list(self._meters.items())
        return {
            "counters": counters,
            "gauges": gauges,
            "histograms": {
                name: {
                    "count": snap.count,
                    "mean_ms": round(snap.mean, 4),
                    "min_ms": round(snap.min_value, 4),
                    "max_ms": round(snap.max_value, 4),
                    "p50_ms": round(snap.p50, 4),
                    "p90_ms": round(snap.p90, 4),
                    "p95_ms": round(snap.p95, 4),
                    "p99_ms": round(snap.p99, 4),
                }
                for name, hist in hist_list
                for snap in (hist.snapshot(),)
            },
            "rates_per_sec": {name: round(m.rate(), 4) for name, m in meter_list},
        }

    def to_json(self) -> str:
        return json.dumps(self.snapshot(), sort_keys=True)
