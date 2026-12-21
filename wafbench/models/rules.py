"""ModSecurity-inspired weighted regex signature baseline detector."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from wafbench.eval.calibration import PlattCalibrator, calibrate_thresholds
from wafbench.models.base import BaseDetector, directory_size_mb
from wafbench.types import CLASSES, CalibrationResult, ParsedHttpRequest, TokenHighlight


@dataclass(frozen=True)
class SignatureRule:
    """Weighted regex rule targeting a single attack family."""

    rule_id: str
    family: str
    pattern: re.Pattern[str]
    weight: float
    description: str


def _compile_default_rules() -> list[SignatureRule]:
    raw_rules = [
        # SQLi
        (
            "SQLI-001",
            "sqli",
            r"(?i)\bunion\s+(?:all\s+)?select\b",
            3.5,
            "UNION SELECT keyword sequence",
        ),
        (
            "SQLI-002",
            "sqli",
            r"(?i)['\"]\s*(?:or|and)\s+(?:\d+\s*=\s*\d+|'[a-z0-9]+'\s*=\s*'[a-z0-9]+')",
            3.0,
            "Boolean tautology expression",
        ),
        (
            "SQLI-003",
            "sqli",
            r"(?i)\b(?:order\s+by\s+\d+|having\s+\d+\s*=\s*\d+|case\s+when\s*\()",
            2.8,
            "SQL clause probe",
        ),
        (
            "SQLI-004",
            "sqli",
            r"(?i)\(\s*select\s+count\s*\(\s*\*\s*\)\s+from\s+",
            3.2,
            "Aggregate subquery pattern",
        ),
        # XSS
        (
            "XSS-001",
            "xss",
            r"(?i)<\s*script[^>]*>.*?<\s*/\s*script\s*>",
            4.0,
            "Script element tag pair",
        ),
        (
            "XSS-002",
            "xss",
            r"(?i)<\s*(?:img|svg|iframe|body|details)[\s/]+[^>]*\bon(?:error|load|focus|toggle)\s*=",
            3.4,
            "Inline DOM event handler attribute",
        ),
        (
            "XSS-003",
            "xss",
            r"(?i)\bjavascript\s*:",
            3.2,
            "JavaScript URI scheme",
        ),
        (
            "XSS-004",
            "xss",
            r"(?i)\bautofocus\s+onfocus\s*=",
            3.0,
            "Autofocus event handler pattern",
        ),
        # SSRF
        (
            "SSRF-001",
            "ssrf",
            r"(?i)(?:https?|gopher|dict)://(?:\[::1\]|127\.0\.0\.1|localhost|192\.0\.2\.\d+|198\.51\.100\.\d+|203\.0\.113\.\d+)(?::\d+)?",
            3.6,
            "Internal or test-net URL reference",
        ),
        (
            "SSRF-002",
            "ssrf",
            r"(?i)(?:https?://)?(?:svc-a|internal-api|loopback|gw-local|metrics-int)\.invalid",
            3.2,
            "Internal .invalid service host reference",
        ),
        (
            "SSRF-003",
            "ssrf",
            r"(?i)\bfile:///[^\s\"'&]+",
            3.2,
            "File URI scheme access",
        ),
        (
            "SSRF-004",
            "ssrf",
            r"(?i)\bx-forwarded-host\s*=\s*(?:192\.0\.2|198\.51\.100|203\.0\.113|127\.0\.0\.1)",
            3.0,
            "Internal forwarded host header",
        ),
        # Path Traversal
        (
            "PT-001",
            "path_traversal",
            r"(?:\.\./|\.\.\\){2,}",
            3.8,
            "Repeated parent-directory traversal",
        ),
        (
            "PT-002",
            "path_traversal",
            r"(?:\.\.\.\.//|\.\.\.\.\\\\)+",
            3.5,
            "Nested dot-dot-slash traversal",
        ),
        (
            "PT-003",
            "path_traversal",
            r"(?i)(?:\.\.%2f|\.\.%5c){1,}",
            3.4,
            "Encoded traversal separator",
        ),
        (
            "PT-004",
            "path_traversal",
            r"(?i)\bx-original-url=.*\.\./",
            3.0,
            "Traversal via X-Original-Url header",
        ),
        # Command Injection
        (
            "CMDI-001",
            "cmdi",
            r"(?:;|\||&&|\|\||%0a)\s*bench_(?:noop|echo|check|probe_stub)\b",
            3.6,
            "Chained shell separator with probe token",
        ),
        (
            "CMDI-002",
            "cmdi",
            r"\$\(\s*[a-z_][a-z0-9_-]*",
            3.4,
            "Command substitution subshell syntax",
        ),
        (
            "CMDI-003",
            "cmdi",
            r"`[a-z_][a-z0-9_ -]*`",
            3.3,
            "Backtick command substitution syntax",
        ),
        (
            "CMDI-004",
            "cmdi",
            r"(?:;|\||&&|\|\|)\s*[a-z_][a-z0-9_-]*\s+--[a-z-]+",
            2.6,
            "Shell separator followed by CLI flag",
        ),
    ]
    return [
        SignatureRule(rule_id=rid, family=fam, pattern=re.compile(pat), weight=w, description=desc)
        for rid, fam, pat, w, desc in raw_rules
    ]


class RuleRegexDetector(BaseDetector):
    """Weighted regex signature detector inspired by classic WAF rulesets."""

    model_type = "rules"

    def __init__(
        self,
        name: str = "rules",
        benign_bias: float = 2.2,
        anomaly_bonus: float = 0.35,
        classes: tuple[str, ...] = CLASSES,
    ) -> None:
        super().__init__(name=name, classes=classes)
        self.benign_bias = benign_bias
        self.anomaly_bonus = anomaly_bonus
        self.rules = _compile_default_rules()
        self._label_to_idx = {label: idx for idx, label in enumerate(self.classes)}
        self._saved_dir: Path | None = None

    def fit(
        self,
        train_requests: Sequence[ParsedHttpRequest],
        train_labels: Sequence[int],
        val_requests: Sequence[ParsedHttpRequest] | None = None,
        val_labels: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Calibrate benign bias lightly against validation or training traffic."""
        refs = val_requests if val_requests else train_requests
        labels = val_labels if val_labels is not None else train_labels
        if not refs:
            return {"benign_bias": self.benign_bias, "rule_count": len(self.rules)}

        best_bias = self.benign_bias
        best_score = -1.0
        for candidate in (1.5, 2.0, 2.2, 2.5, 3.0):
            self.benign_bias = candidate
            probas = self.predict_proba(refs)
            preds = (1.0 - probas[:, 0] >= 0.5).astype(np.int64)
            y_bin = (np.asarray(labels) > 0).astype(np.int64)
            tp = int(np.sum((preds == 1) & (y_bin == 1)))
            fp = int(np.sum((preds == 1) & (y_bin == 0)))
            fn = int(np.sum((preds == 0) & (y_bin == 1)))
            f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
            if f1 > best_score:
                best_score = f1
                best_bias = candidate

        self.benign_bias = best_bias
        self._platt: PlattCalibrator | None = None
        cal_result: dict[str, Any] = {
            "benign_bias": self.benign_bias,
            "rule_count": len(self.rules),
            "calibration_binary_f1": round(best_score, 4),
        }
        if val_requests and val_labels is not None:
            raw_val_proba = self.predict_proba_raw(val_requests)
            platt = PlattCalibrator()
            a, b = platt.fit(raw_val_proba, val_labels)
            self._platt = platt
            self.posthoc_method = "platt"
            self.platt_a = a
            self.platt_b = b
            val_proba = platt.transform_proba(raw_val_proba)
            self.calibration = calibrate_thresholds(val_labels, val_proba, classes=self.classes)
            self.calibrated_threshold = self.calibration.threshold_macro_f1
            cal_result["platt_a"] = a
            cal_result["platt_b"] = b
            cal_result["calibrated_threshold"] = round(self.calibrated_threshold, 4)
            cal_result["val_macro_f1_tuned"] = round(self.calibration.val_macro_f1_tuned, 4)
        return cal_result

    def _score_single(self, request: ParsedHttpRequest) -> np.ndarray:
        logits = np.zeros(len(self.classes), dtype=np.float64)
        logits[0] = self.benign_bias

        # Inspect canonical text without deep multi-pass decoding (mirrors edge regex WAFs).
        text = request.canonical_text
        matched_any = False
        for rule in self.rules:
            if rule.pattern.search(text):
                idx = self._label_to_idx.get(rule.family)
                if idx is not None:
                    logits[idx] += rule.weight
                    matched_any = True

        # Subtle weight for parser evasion indicators only if structural signal exists.
        if matched_any and request.anomalies:
            bonus = min(1.0, len(request.anomalies) * self.anomaly_bonus)
            best_attack = int(np.argmax(logits[1:])) + 1
            logits[best_attack] += bonus

        logits -= np.max(logits)
        exp_vals = np.exp(logits)
        return exp_vals / np.sum(exp_vals)

    def predict_proba_raw(self, requests: Sequence[ParsedHttpRequest]) -> np.ndarray:
        if not requests:
            return np.zeros((0, len(self.classes)), dtype=np.float64)
        return np.vstack([self._score_single(req) for req in requests])

    def predict_proba(self, requests: Sequence[ParsedHttpRequest]) -> np.ndarray:
        raw = self.predict_proba_raw(requests)
        platt = getattr(self, "_platt", None)
        if platt is not None and raw.shape[0] > 0:
            return platt.transform_proba(raw)
        return raw

    def explain(self, request: ParsedHttpRequest, top_k: int = 5) -> list[TokenHighlight]:
        text = request.canonical_text
        highlights: list[TokenHighlight] = []
        for rule in self.rules:
            match = rule.pattern.search(text)
            if match:
                highlights.append(
                    TokenHighlight(
                        start=match.start(),
                        end=match.end(),
                        text=match.group(0)[:80],
                        weight=round(rule.weight, 4),
                        reason=f"{rule.rule_id}:{rule.description}",
                    )
                )
        highlights.sort(key=lambda h: h.weight, reverse=True)
        return highlights[:top_k]

    def save(self, directory: str | Path) -> Path:
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        metadata = {
            "model_type": self.model_type,
            "name": self.name,
            "classes": list(self.classes),
            "benign_bias": self.benign_bias,
            "anomaly_bonus": self.anomaly_bonus,
            "rule_count": len(self.rules),
            "calibrated_threshold": self.calibrated_threshold,
            "calibration": self.calibration.model_dump() if self.calibration else None,
            "posthoc_method": self.posthoc_method,
            "platt_a": self.platt_a,
            "platt_b": self.platt_b,
        }
        (out / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        self._saved_dir = out
        return out

    @classmethod
    def load(cls, directory: str | Path) -> RuleRegexDetector:
        in_dir = Path(directory)
        metadata = json.loads((in_dir / "metadata.json").read_text(encoding="utf-8"))
        detector = cls(
            name=metadata.get("name", "rules"),
            benign_bias=float(metadata.get("benign_bias", 2.2)),
            anomaly_bonus=float(metadata.get("anomaly_bonus", 0.35)),
            classes=tuple(metadata.get("classes", CLASSES)),
        )
        detector.calibrated_threshold = float(metadata.get("calibrated_threshold", 0.5))
        if metadata.get("calibration") is not None:
            detector.calibration = CalibrationResult.model_validate(metadata["calibration"])
        detector.posthoc_method = str(metadata.get("posthoc_method", "none"))
        if metadata.get("platt_a") is not None and metadata.get("platt_b") is not None:
            detector.platt_a = float(metadata["platt_a"])
            detector.platt_b = float(metadata["platt_b"])
            detector._platt = PlattCalibrator(detector.platt_a, detector.platt_b)
        detector._saved_dir = in_dir
        return detector

    def parameter_count(self) -> int:
        return len(self.rules)

    def footprint_mb(self) -> float:
        if self._saved_dir is not None and self._saved_dir.exists():
            return max(directory_size_mb(self._saved_dir), 0.001)
        return 0.01
