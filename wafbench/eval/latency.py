"""Per-request latency percentile, batch scaling, and ONNX Runtime profiler."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from wafbench.models.base import BaseDetector
from wafbench.models.char_cnn import CharCnnBiGruDetector
from wafbench.models.onnx_export import (
    ONNXRUNTIME_AVAILABLE,
    OnnxRuntimeSessionWrapper,
    export_detector_to_onnx,
)
from wafbench.models.transformer import TinyTransformerDetector
from wafbench.types import BatchLatencyPoint, LatencyMetrics, ParsedHttpRequest


def _sync_if_cuda(device_label: str) -> None:
    if device_label.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def profile_latency(
    detector: BaseDetector,
    requests: Sequence[ParsedHttpRequest],
    *,
    num_runs: int = 200,
    warmup: int = 20,
    batch_size: int = 32,
    device: str | None = None,
) -> LatencyMetrics:
    """Profile single-request latency (p50/p95/p99) and batch throughput."""
    if not requests:
        raise ValueError("Cannot profile latency on an empty request list.")

    original_device = detector.device_info()
    if device is not None:
        detector.set_device(device)
    actual_device = detector.device_info()

    try:
        n_warm = min(warmup, max(1, num_runs // 2))
        for i in range(n_warm):
            detector.predict_proba([requests[i % len(requests)]])
        _sync_if_cuda(actual_device)

        latencies_ms: list[float] = []
        for i in range(num_runs):
            sample = requests[i % len(requests)]
            _sync_if_cuda(actual_device)
            t0 = time.perf_counter()
            detector.predict_proba([sample])
            _sync_if_cuda(actual_device)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        lat_arr = np.asarray(latencies_ms, dtype=np.float64)
        mean_ms = float(np.mean(lat_arr))
        p50_ms = float(np.percentile(lat_arr, 50))
        p95_ms = float(np.percentile(lat_arr, 95))
        p99_ms = float(np.percentile(lat_arr, 99))
        single_rps = 1000.0 / max(mean_ms, 1e-6)

        eff_batch = max(1, min(batch_size, len(requests)))
        batch_items = list(requests[:eff_batch])
        batches = max(5, min(20, num_runs // 10))
        _sync_if_cuda(actual_device)
        t_batch_start = time.perf_counter()
        for _ in range(batches):
            detector.predict_proba(batch_items)
        _sync_if_cuda(actual_device)
        elapsed_batch = max(time.perf_counter() - t_batch_start, 1e-9)
        batch_rps = (batches * eff_batch) / elapsed_batch

        return LatencyMetrics(
            device=actual_device,
            num_runs=num_runs,
            batch_size=eff_batch,
            p50_ms=round(p50_ms, 4),
            p95_ms=round(p95_ms, 4),
            p99_ms=round(p99_ms, 4),
            mean_ms=round(mean_ms, 4),
            single_req_per_sec=round(single_rps, 1),
            batch_req_per_sec=round(batch_rps, 1),
            footprint_mb=round(detector.footprint_mb(), 4),
            parameter_count=detector.parameter_count(),
        )
    finally:
        if device is not None and original_device != actual_device:
            detector.set_device(original_device)


def profile_batch_scaling(
    detector: BaseDetector,
    requests: Sequence[ParsedHttpRequest],
    *,
    batch_sizes: Sequence[int] = (1, 8, 32, 64),
    num_runs: int = 35,
    warmup: int = 6,
    device: str | None = None,
    runtime: str = "pytorch",
) -> list[BatchLatencyPoint]:
    """Profile batch latency and throughput across multiple batch sizes."""
    if not requests:
        raise ValueError("Cannot profile batch scaling on an empty request list.")

    original_device = detector.device_info()
    if device is not None:
        detector.set_device(device)
    actual_device = detector.device_info()
    eff_runtime = runtime if detector.model_type in ("char_cnn", "tiny_transformer") else "cpu"

    points: list[BatchLatencyPoint] = []
    try:
        for bsz in batch_sizes:
            batch_items = [requests[i % len(requests)] for i in range(bsz)]
            for _ in range(warmup):
                detector.predict_proba(batch_items)
            _sync_if_cuda(actual_device)

            times_ms: list[float] = []
            for _ in range(num_runs):
                _sync_if_cuda(actual_device)
                t0 = time.perf_counter()
                detector.predict_proba(batch_items)
                _sync_if_cuda(actual_device)
                times_ms.append((time.perf_counter() - t0) * 1000.0)

            arr = np.asarray(times_ms, dtype=np.float64)
            p50 = float(np.percentile(arr, 50))
            p95 = float(np.percentile(arr, 95))
            p99 = float(np.percentile(arr, 99))
            mean_ms = float(np.mean(arr))
            rps = (bsz * 1000.0) / max(mean_ms, 1e-6)
            points.append(
                BatchLatencyPoint(
                    batch_size=int(bsz),
                    device=actual_device,
                    runtime=eff_runtime,
                    p50_ms=round(p50, 4),
                    p95_ms=round(p95, 4),
                    p99_ms=round(p99, 4),
                    per_request_p50_ms=round(p50 / bsz, 4),
                    per_request_p95_ms=round(p95 / bsz, 4),
                    throughput_req_per_sec=round(rps, 1),
                )
            )
    finally:
        if device is not None and original_device != actual_device:
            detector.set_device(original_device)
    return points


def profile_onnx_batch_scaling(
    detector: CharCnnBiGruDetector | TinyTransformerDetector,
    requests: Sequence[ParsedHttpRequest],
    onnx_path: str | Path,
    *,
    batch_sizes: Sequence[int] = (1, 8, 32, 64),
    num_runs: int = 35,
    warmup: int = 6,
) -> list[BatchLatencyPoint]:
    """Export detector to ONNX and profile CPU ONNX Runtime across batch sizes.

    Returns an empty list gracefully if ``onnxruntime`` is not installed.
    """
    if not ONNXRUNTIME_AVAILABLE or not requests:
        return []

    out_path = export_detector_to_onnx(detector, onnx_path)
    wrapper = OnnxRuntimeSessionWrapper(out_path, max_len=detector.max_len)

    points: list[BatchLatencyPoint] = []
    for bsz in batch_sizes:
        batch_items = [requests[i % len(requests)] for i in range(bsz)]
        ids = wrapper.vocab.encode_batch([r.canonical_text for r in batch_items], wrapper.max_len)
        for _ in range(warmup):
            wrapper.predict_ids(ids)

        times_ms: list[float] = []
        for _ in range(num_runs):
            t0 = time.perf_counter()
            wrapper.predict_ids(ids)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        arr = np.asarray(times_ms, dtype=np.float64)
        p50 = float(np.percentile(arr, 50))
        p95 = float(np.percentile(arr, 95))
        p99 = float(np.percentile(arr, 99))
        mean_ms = float(np.mean(arr))
        rps = (bsz * 1000.0) / max(mean_ms, 1e-6)
        points.append(
            BatchLatencyPoint(
                batch_size=int(bsz),
                device="cpu",
                runtime="onnxruntime",
                p50_ms=round(p50, 4),
                p95_ms=round(p95, 4),
                p99_ms=round(p99, 4),
                per_request_p50_ms=round(p50 / bsz, 4),
                per_request_p95_ms=round(p95 / bsz, 4),
                throughput_req_per_sec=round(rps, 1),
            )
        )
    return points
