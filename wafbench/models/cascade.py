"""Two-stage hybrid Cascade WAF detector (fast gate -> deep neural escalation)."""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

from wafbench.eval.calibration import calibrate_thresholds
from wafbench.eval.explain import sliding_window_occlusion_saliency
from wafbench.eval.metrics import recall_at_fpr
from wafbench.models.base import BaseDetector, directory_size_mb
from wafbench.models.char_cnn import CharCnnBiGruDetector
from wafbench.models.onnx_export import (
    ONNXRUNTIME_AVAILABLE,
    OnnxRuntimeSessionWrapper,
    export_detector_to_onnx,
)
from wafbench.models.transformer import TinyTransformerDetector
from wafbench.obfuscation import ObfuscationLevel, ObfuscationPipeline
from wafbench.parsing import HttpRequestParser
from wafbench.types import CLASSES, CalibrationResult, ParsedHttpRequest, Sample, TokenHighlight


class CascadeDetector(BaseDetector):
    """Two-stage hybrid detector combining fast canonicalized Stage 1 + deep Stage 2.

    - **Stage 1 (Fast Gate):** Deep canonicalization + calibrated fast detector
      (e.g., ``tfidf_lgbm``). Requests with risk ``< tau_low`` or ``> tau_high``
      exit immediately.
    - **Stage 2 (Deep Escalation):** Only ambiguous requests inside
      ``[tau_low, tau_high]`` are escalated to ``stage2`` (automatically using
      ONNX Runtime CPU when available and ``use_onnx=True``).
    """

    model_type = "cascade"

    def __init__(
        self,
        name: str = "cascade_waf",
        *,
        stage1: BaseDetector,
        stage2: BaseDetector,
        tau_low: float = 0.25,
        tau_high: float = 0.75,
        blend_alpha: float = 0.5,
        deep_canonicalize: bool = True,
        use_onnx: bool = True,
        max_escalation_rate: float = 0.15,
        classes: tuple[str, ...] = CLASSES,
    ) -> None:
        super().__init__(name=name, classes=classes)
        self.stage1 = stage1
        self.stage2 = stage2
        self.tau_low = float(tau_low)
        self.tau_high = float(tau_high)
        self.blend_alpha = float(np.clip(blend_alpha, 0.0, 1.0))
        self.deep_canonicalize = deep_canonicalize
        self.use_onnx = use_onnx
        self.max_escalation_rate = float(max_escalation_rate)
        self._deep_parser = HttpRequestParser(deep_canonicalize=True)
        self._onnx_wrapper: OnnxRuntimeSessionWrapper | None = None
        self._onnx_path: Path | None = None
        self._saved_dir: Path | None = None
        self.last_escalation_rate: float = 0.0
        self.total_scored: int = 0
        self.total_escalated: int = 0
        self.posthoc_method = "cascade_gate"

    @property
    def escalation_rate(self) -> float:
        """Cumulative fraction of scored requests escalated to Stage 2."""
        if self.total_scored == 0:
            return 0.0
        return self.total_escalated / self.total_scored

    def reset_stats(self) -> None:
        """Reset escalation counters before a fresh evaluation pass."""
        self.last_escalation_rate = 0.0
        self.total_scored = 0
        self.total_escalated = 0

    def _prepare_requests(self, requests: Sequence[ParsedHttpRequest]) -> list[ParsedHttpRequest]:
        if not self.deep_canonicalize:
            return list(requests)
        return [self._deep_parser.parse(req.raw_text) if req.raw_text else req for req in requests]

    def _stage2_predict_proba(self, requests: Sequence[ParsedHttpRequest]) -> np.ndarray:
        if self.use_onnx and self._onnx_wrapper is not None and self.stage2.device_info() == "cpu":
            probs = self._onnx_wrapper.predict_proba(requests)
            if (
                isinstance(self.stage2, (CharCnnBiGruDetector, TinyTransformerDetector))
                and self.stage2.temperature is not None
                and abs(self.stage2.temperature - 1.0) > 1e-4
            ):
                eps = 1e-6
                logits = np.log(np.clip(probs, eps, 1.0))
                scaled = logits / max(self.stage2.temperature, 0.1)
                scaled -= np.max(scaled, axis=-1, keepdims=True)
                exp_v = np.exp(scaled)
                return (exp_v / np.sum(exp_v, axis=-1, keepdims=True)).astype(np.float64)
            return probs
        return self.stage2.predict_proba(requests)

    def _ensure_onnx(self, onnx_path: Path) -> None:
        if (
            self.use_onnx
            and ONNXRUNTIME_AVAILABLE
            and isinstance(self.stage2, (CharCnnBiGruDetector, TinyTransformerDetector))
        ):
            if not onnx_path.exists():
                export_detector_to_onnx(self.stage2, onnx_path)
            self._onnx_path = onnx_path
            self._onnx_wrapper = OnnxRuntimeSessionWrapper(onnx_path, max_len=self.stage2.max_len)

    def fit(
        self,
        train_requests: Sequence[ParsedHttpRequest],
        train_labels: Sequence[int],
        val_requests: Sequence[ParsedHttpRequest] | None = None,
        val_labels: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Tune gate thresholds using validation requests (stages assumed pre-trained)."""
        _ = (train_requests, train_labels)
        if not val_requests or val_labels is None:
            return {
                "tau_low": self.tau_low,
                "tau_high": self.tau_high,
                "blend_alpha": self.blend_alpha,
            }
        return self._tune_from_prepared(val_requests, val_labels)

    def tune_gate(
        self,
        val_samples: Sequence[Sample],
        *,
        max_escalation_rate: float | None = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Tune ``(tau_low, tau_high, blend_alpha)`` on clean + mild-obfuscated val split."""
        if max_escalation_rate is not None:
            self.max_escalation_rate = float(max_escalation_rate)
        pipe = ObfuscationPipeline()
        val_reqs: list[ParsedHttpRequest] = []
        val_labels: list[int] = []
        for idx, sample in enumerate(val_samples):
            val_reqs.append(self._deep_parser.parse(sample.request))
            val_labels.append(sample.label_id)
            if sample.label != "benign" and idx % 2 == 0:
                mut_req, _ = pipe.mutate_request(
                    sample.request,
                    level=ObfuscationLevel.L2,
                    seed=seed + idx * 19,
                    family=sample.label,
                )
                val_reqs.append(self._deep_parser.parse(mut_req))
                val_labels.append(sample.label_id)
        return self._tune_from_prepared(val_reqs, val_labels)

    def _tune_from_prepared(
        self,
        val_requests: Sequence[ParsedHttpRequest],
        val_labels: Sequence[int],
    ) -> dict[str, Any]:
        prep = self._prepare_requests(val_requests)
        y_true = np.asarray(val_labels, dtype=np.int64)
        y_bin = (y_true > 0).astype(np.int64)
        p1 = self.stage1.predict_proba(prep)
        p2 = self._stage2_predict_proba(prep)
        r1 = 1.0 - p1[:, 0]

        best_score = -1.0
        best_cfg = (self.tau_low, self.tau_high, self.blend_alpha, 0.0, 0.0)

        tau_low_grid = (0.05, 0.12, 0.20, 0.30, 0.40)
        tau_high_grid = (0.55, 0.65, 0.75, 0.85, 0.95)
        alpha_grid = (0.25, 0.5, 0.7)

        for tl in tau_low_grid:
            for th in tau_high_grid:
                if tl >= th:
                    continue
                esc_mask = (r1 >= tl) & (r1 <= th)
                esc_rate = float(np.mean(esc_mask))
                if esc_rate > self.max_escalation_rate + 1e-6:
                    continue
                for alpha in alpha_grid:
                    blended = p1.copy()
                    if np.any(esc_mask):
                        blended[esc_mask] = (1.0 - alpha) * p1[esc_mask] + alpha * p2[esc_mask]
                    risk = 1.0 - blended[:, 0]
                    pred_bin = (risk >= 0.5).astype(np.int64)
                    pred_multi = np.zeros_like(y_true)
                    blk = pred_bin == 1
                    if np.any(blk):
                        pred_multi[blk] = np.argmax(blended[blk, 1:], axis=1) + 1
                    mf1 = float(
                        f1_score(
                            y_true,
                            pred_multi,
                            labels=list(range(len(self.classes))),
                            average="macro",
                            zero_division=0,
                        )
                    )
                    r01 = recall_at_fpr(y_bin, risk, 0.001)
                    # Favor higher Macro-F1 and low-FPR recall, slight preference for lower esc.
                    objective = 0.6 * mf1 + 0.4 * r01 - 0.02 * esc_rate
                    if objective > best_score:
                        best_score = objective
                        best_cfg = (tl, th, alpha, esc_rate, mf1)

        self.tau_low, self.tau_high, self.blend_alpha = best_cfg[0], best_cfg[1], best_cfg[2]
        self.reset_stats()
        final_val_proba = self.predict_proba(prep)
        self.calibration = calibrate_thresholds(y_true, final_val_proba, classes=self.classes)
        self.calibrated_threshold = self.calibration.threshold_macro_f1
        val_esc = self.last_escalation_rate
        self.reset_stats()
        return {
            "tau_low": self.tau_low,
            "tau_high": self.tau_high,
            "blend_alpha": self.blend_alpha,
            "val_escalation_rate": round(val_esc, 4),
            "val_macro_f1_tuned": round(self.calibration.val_macro_f1_tuned, 4),
            "calibrated_threshold": round(self.calibrated_threshold, 4),
        }

    def predict_proba_raw(self, requests: Sequence[ParsedHttpRequest]) -> np.ndarray:
        if not requests:
            return np.zeros((0, len(self.classes)), dtype=np.float64)
        prep = self._prepare_requests(requests)
        p1 = self.stage1.predict_proba_raw(prep)
        r1 = 1.0 - p1[:, 0]
        esc_mask = (r1 >= self.tau_low) & (r1 <= self.tau_high)
        out = p1.copy()
        if np.any(esc_mask):
            esc_reqs = [prep[i] for i, flag in enumerate(esc_mask) if flag]
            p2 = self.stage2.predict_proba_raw(esc_reqs)
            out[esc_mask] = (1.0 - self.blend_alpha) * p1[esc_mask] + self.blend_alpha * p2
        return out

    def predict_proba(self, requests: Sequence[ParsedHttpRequest]) -> np.ndarray:
        if not requests:
            self.last_escalation_rate = 0.0
            return np.zeros((0, len(self.classes)), dtype=np.float64)
        prep = self._prepare_requests(requests)
        p1 = self.stage1.predict_proba(prep)
        r1 = 1.0 - p1[:, 0]
        esc_mask = (r1 >= self.tau_low) & (r1 <= self.tau_high)
        esc_count = int(np.sum(esc_mask))

        out = p1.copy()
        if esc_count > 0:
            esc_reqs = [prep[i] for i, flag in enumerate(esc_mask) if flag]
            p2 = self._stage2_predict_proba(esc_reqs)
            out[esc_mask] = (1.0 - self.blend_alpha) * p1[esc_mask] + self.blend_alpha * p2

        self.last_escalation_rate = esc_count / len(requests)
        self.total_scored += len(requests)
        self.total_escalated += esc_count
        return out

    def was_escalated(self, request: ParsedHttpRequest) -> bool:
        """Check whether a single request falls inside the Stage 2 escalation band."""
        prep = self._prepare_requests([request])
        r1 = float(1.0 - self.stage1.predict_proba(prep)[0, 0])
        return self.tau_low <= r1 <= self.tau_high

    def explain(self, request: ParsedHttpRequest, top_k: int = 5) -> list[TokenHighlight]:
        prep = self._prepare_requests([request])[0]
        if self.was_escalated(request):
            return sliding_window_occlusion_saliency(self.stage2, prep, top_k=top_k)
        return self.stage1.explain(prep, top_k=top_k)

    def save(self, directory: str | Path) -> Path:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        stage1_dir = out / "stage1"
        stage2_dir = out / "stage2"
        self.stage1.save(stage1_dir)
        self.stage2.save(stage2_dir)

        onnx_rel: str | None = None
        if (
            self.use_onnx
            and ONNXRUNTIME_AVAILABLE
            and isinstance(self.stage2, (CharCnnBiGruDetector, TinyTransformerDetector))
        ):
            onnx_target = out / "stage2.onnx"
            if self._onnx_path is not None and self._onnx_path.exists():
                if self._onnx_path.resolve() != onnx_target.resolve():
                    shutil.copy2(self._onnx_path, onnx_target)
            else:
                export_detector_to_onnx(self.stage2, onnx_target)
            onnx_rel = "stage2.onnx"

        metadata = {
            "model_type": self.model_type,
            "name": self.name,
            "classes": list(self.classes),
            "stage1_name": self.stage1.name,
            "stage2_name": self.stage2.name,
            "tau_low": self.tau_low,
            "tau_high": self.tau_high,
            "blend_alpha": self.blend_alpha,
            "deep_canonicalize": self.deep_canonicalize,
            "use_onnx": self.use_onnx,
            "onnx_file": onnx_rel,
            "max_escalation_rate": self.max_escalation_rate,
            "calibrated_threshold": self.calibrated_threshold,
            "calibration": self.calibration.model_dump() if self.calibration else None,
            "posthoc_method": self.posthoc_method,
        }
        (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        self._saved_dir = out
        return out

    @classmethod
    def load(cls, directory: str | Path) -> CascadeDetector:
        from wafbench.models.registry import load_detector

        in_dir = Path(directory)
        meta = json.loads((in_dir / "metadata.json").read_text(encoding="utf-8"))
        stage1 = load_detector(in_dir / "stage1")
        stage2 = load_detector(in_dir / "stage2")
        detector = cls(
            name=meta.get("name", "cascade_waf"),
            stage1=stage1,
            stage2=stage2,
            tau_low=float(meta.get("tau_low", 0.25)),
            tau_high=float(meta.get("tau_high", 0.75)),
            blend_alpha=float(meta.get("blend_alpha", 0.5)),
            deep_canonicalize=bool(meta.get("deep_canonicalize", True)),
            use_onnx=bool(meta.get("use_onnx", True)),
            max_escalation_rate=float(meta.get("max_escalation_rate", 0.15)),
            classes=tuple(meta.get("classes", CLASSES)),
        )
        detector.calibrated_threshold = float(meta.get("calibrated_threshold", 0.5))
        if meta.get("calibration") is not None:
            detector.calibration = CalibrationResult.model_validate(meta["calibration"])
        onnx_rel = meta.get("onnx_file")
        if onnx_rel and ONNXRUNTIME_AVAILABLE:
            onnx_path = in_dir / onnx_rel
            if onnx_path.exists():
                detector._ensure_onnx(onnx_path)
        detector._saved_dir = in_dir
        return detector

    def parameter_count(self) -> int:
        return self.stage1.parameter_count() + self.stage2.parameter_count()

    def footprint_mb(self) -> float:
        if self._saved_dir is not None and self._saved_dir.exists():
            return directory_size_mb(self._saved_dir)
        return self.stage1.footprint_mb() + self.stage2.footprint_mb()

    def device_info(self) -> str:
        if self._onnx_wrapper is not None and self.stage2.device_info() == "cpu":
            return "cpu+onnx"
        return self.stage2.device_info()

    def set_device(self, device: str) -> None:
        self.stage1.set_device(device)
        self.stage2.set_device(device)
