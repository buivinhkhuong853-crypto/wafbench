"""Thread-safe Prometheus text exposition metrics store."""

from __future__ import annotations

import threading
from collections import Counter

_LATENCY_BUCKETS_MS: tuple[float, ...] = (0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0)


class PrometheusMetricsStore:
    """In-process Prometheus metrics collector for request counts and latency."""

    def __init__(self, model_name: str, footprint_mb: float) -> None:
        self.model_name = model_name
        self.footprint_bytes = int(footprint_mb * 1024 * 1024)
        self._lock = threading.Lock()
        self._requests_total: Counter[tuple[str, str]] = Counter()
        self._bucket_counts: list[int] = [0] * len(_LATENCY_BUCKETS_MS)
        self._inf_count = 0
        self._latency_sum_ms = 0.0

    def record(self, verdict: str, attack_family: str, latency_ms: float) -> None:
        """Record one scored HTTP request."""
        with self._lock:
            self._requests_total[(verdict, attack_family)] += 1
            for idx, bound in enumerate(_LATENCY_BUCKETS_MS):
                if latency_ms <= bound:
                    self._bucket_counts[idx] += 1
            self._inf_count += 1
            self._latency_sum_ms += latency_ms

    def render(self) -> str:
        """Render metrics in Prometheus text exposition format 0.0.4."""
        with self._lock:
            lines: list[str] = [
                "# HELP wafbench_requests_total Total HTTP requests scored by WAFBench.",
                "# TYPE wafbench_requests_total counter",
            ]
            for (verdict, family), count in sorted(self._requests_total.items()):
                lines.append(
                    f'wafbench_requests_total{{model="{self.model_name}",'
                    f'verdict="{verdict}",family="{family}"}} {count}'
                )
            lines.extend(
                [
                    "# HELP wafbench_inference_latency_ms Inference latency histogram (ms).",
                    "# TYPE wafbench_inference_latency_ms histogram",
                ]
            )
            for bound, count in zip(_LATENCY_BUCKETS_MS, self._bucket_counts, strict=True):
                lines.append(
                    f'wafbench_inference_latency_ms_bucket{{model="{self.model_name}",'
                    f'le="{bound}"}} {count}'
                )
            lines.append(
                f'wafbench_inference_latency_ms_bucket{{model="{self.model_name}",'
                f'le="+Inf"}} {self._inf_count}'
            )
            lines.append(
                f'wafbench_inference_latency_ms_sum{{model="{self.model_name}"}} '
                f"{self._latency_sum_ms:.4f}"
            )
            lines.append(
                f'wafbench_inference_latency_ms_count{{model="{self.model_name}"}} '
                f"{self._inf_count}"
            )
            lines.extend(
                [
                    "# HELP wafbench_model_footprint_bytes Serialized detector footprint in bytes.",
                    "# TYPE wafbench_model_footprint_bytes gauge",
                    f'wafbench_model_footprint_bytes{{model="{self.model_name}"}} '
                    f"{self.footprint_bytes}",
                ]
            )
            return "\n".join(lines) + "\n"
