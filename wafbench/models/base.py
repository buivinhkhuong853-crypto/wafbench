"""Abstract base interface shared across all WAFBench detectors."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from wafbench.types import (
    CLASSES,
    ID_TO_LABEL,
    CalibrationResult,
    ParsedHttpRequest,
    Prediction,
    Sample,
    TokenHighlight,
    Verdict,
)


def build_prediction(
    request: ParsedHttpRequest,
    proba: np.ndarray,
    *,
    threshold: float = 0.5,
    latency_ms: float = 0.0,
    highlights: list[TokenHighlight] | None = None,
    classes: tuple[str, ...] = CLASSES,
) -> Prediction:
    """Convert a class probability vector into a structured ``Prediction``."""
    probs = np.asarray(proba, dtype=np.float64)
    probs = np.clip(probs, 0.0, 1.0)
    total = float(probs.sum())
    if total > 0.0:
        probs = probs / total
    else:
        probs = np.full(len(classes), 1.0 / len(classes), dtype=np.float64)

    prob_dict = {classes[i]: round(float(probs[i]), 6) for i in range(len(classes))}
    risk_score = float(1.0 - probs[0])
    verdict: Verdict = "block" if risk_score >= threshold else "allow"

    if verdict == "block" and len(probs) > 1:
        attack_idx = int(np.argmax(probs[1:])) + 1
        attack_family = classes[attack_idx]
        predicted_label_id = attack_idx
    else:
        predicted_label_id = 0
        attack_family = "benign"

    return Prediction(
        verdict=verdict,
        attack_family=attack_family,
        risk_score=round(risk_score, 6),
        predicted_label_id=predicted_label_id,
        class_probabilities=prob_dict,
        latency_ms=round(latency_ms, 4),
        highlights=highlights or [],
        anomalies=list(request.anomalies),
    )


def directory_size_mb(path: Path) -> float:
    """Return total size of files in a directory in megabytes."""
    if not path.exists():
        return 0.0
    total_bytes = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total_bytes / (1024.0 * 1024.0)


def merge_char_saliency(
    text: str,
    scores: np.ndarray,
    *,
    top_k: int = 3,
    min_len: int = 3,
    reason: str = "neural_saliency",
) -> list[TokenHighlight]:
    """Merge highest-salience contiguous character regions into highlights."""
    length = min(len(text), len(scores))
    if length == 0:
        return []
    clipped = np.asarray(scores[:length], dtype=np.float64)
    max_val = float(clipped.max())
    if max_val <= 1e-12:
        return []
    norm = clipped / max_val
    cutoff = float(np.quantile(norm, 0.85))
    active = norm >= max(cutoff, 0.35)

    spans: list[tuple[int, int, float]] = []
    start: int | None = None
    for idx in range(length):
        if active[idx] and start is None:
            start = idx
        elif not active[idx] and start is not None:
            if idx - start >= min_len:
                spans.append((start, idx, float(norm[start:idx].mean())))
            start = None
    if start is not None and length - start >= min_len:
        spans.append((start, length, float(norm[start:length].mean())))

    spans.sort(key=lambda item: item[2], reverse=True)
    return [
        TokenHighlight(
            start=s,
            end=e,
            text=text[s:e][:80],
            weight=round(w, 4),
            reason=reason,
        )
        for s, e, w in spans[:top_k]
    ]


class BaseDetector(ABC):
    """Abstract base class for rule, classical ML, and neural WAF detectors."""

    model_type: str = "base"

    def __init__(self, name: str, classes: tuple[str, ...] = CLASSES) -> None:
        self.name = name
        self.classes = classes
        self.id2label = {i: ID_TO_LABEL[i] for i in range(len(classes))}
        self.calibrated_threshold: float = 0.5
        self.calibration: CalibrationResult | None = None
        self.posthoc_method: str = "none"
        self.temperature: float | None = None
        self.platt_a: float | None = None
        self.platt_b: float | None = None

    @abstractmethod
    def fit(
        self,
        train_requests: Sequence[ParsedHttpRequest],
        train_labels: Sequence[int],
        val_requests: Sequence[ParsedHttpRequest] | None = None,
        val_labels: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Train or calibrate the detector and return training summary metrics."""

    @abstractmethod
    def predict_proba(self, requests: Sequence[ParsedHttpRequest]) -> np.ndarray:
        """Return probability matrix of shape ``(len(requests), len(classes))``."""

    def predict_proba_raw(self, requests: Sequence[ParsedHttpRequest]) -> np.ndarray:
        """Return uncalibrated probability matrix before post-hoc scaling."""
        return self.predict_proba(requests)

    def predict(
        self,
        request: ParsedHttpRequest,
        *,
        threshold: float | None = None,
        include_explanation: bool = False,
    ) -> Prediction:
        """Score a single parsed HTTP request and optionally attach highlights."""
        eff_threshold = self.calibrated_threshold if threshold is None else threshold
        t0 = time.perf_counter()
        proba = self.predict_proba([request])[0]
        highlights = self.explain(request) if include_explanation else []
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return build_prediction(
            request,
            proba,
            threshold=eff_threshold,
            latency_ms=latency_ms,
            highlights=highlights,
            classes=self.classes,
        )

    def predict_batch(
        self,
        requests: Sequence[ParsedHttpRequest],
        *,
        threshold: float | None = None,
        include_explanation: bool = False,
    ) -> list[Prediction]:
        """Score a batch of parsed HTTP requests."""
        if not requests:
            return []
        eff_threshold = self.calibrated_threshold if threshold is None else threshold
        t0 = time.perf_counter()
        probas = self.predict_proba(requests)
        per_item_ms = ((time.perf_counter() - t0) * 1000.0) / len(requests)
        predictions: list[Prediction] = []
        for req, prob in zip(requests, probas, strict=True):
            highlights = self.explain(req) if include_explanation else []
            predictions.append(
                build_prediction(
                    req,
                    prob,
                    threshold=eff_threshold,
                    latency_ms=per_item_ms,
                    highlights=highlights,
                    classes=self.classes,
                )
            )
        return predictions

    @abstractmethod
    def explain(self, request: ParsedHttpRequest, top_k: int = 5) -> list[TokenHighlight]:
        """Return top contributing character spans for a request."""

    @abstractmethod
    def save(self, directory: str | Path) -> Path:
        """Persist detector weights and metadata to ``directory``."""

    @classmethod
    @abstractmethod
    def load(cls, directory: str | Path) -> BaseDetector:
        """Restore a persisted detector from ``directory``."""

    @abstractmethod
    def parameter_count(self) -> int:
        """Return number of learnable parameters (or active rules for rule engines)."""

    @abstractmethod
    def footprint_mb(self) -> float:
        """Return serialized or estimated model footprint in megabytes."""

    def device_info(self) -> str:
        """Return execution device label (e.g., ``cpu`` or ``cuda``)."""
        return "cpu"

    def set_device(self, device: str) -> None:
        """Optionally move model onto ``cpu`` or ``cuda`` for inference profiling."""
        _ = device

    @staticmethod
    def labels_from_samples(samples: Sequence[Sample]) -> list[int]:
        """Extract integer labels from a sequence of samples."""
        return [s.label_id for s in samples]
