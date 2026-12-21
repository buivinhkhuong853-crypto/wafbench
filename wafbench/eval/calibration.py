"""Threshold and post-hoc probability calibration (Temperature & Platt scaling)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.metrics import f1_score

from wafbench.eval.metrics import recall_at_fpr
from wafbench.types import (
    CLASSES,
    CalibrationResult,
    PostHocCalibrationReport,
    ReliabilityCurve,
)

_EPS = 1e-6


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.maximum(np.sum(exp_vals, axis=-1, keepdims=True), _EPS)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def brier_score(y_bin: np.ndarray, risk_scores: np.ndarray) -> float:
    """Compute binary Brier score (mean squared probability error)."""
    y = np.asarray(y_bin, dtype=np.float64)
    p = np.clip(np.asarray(risk_scores, dtype=np.float64), 0.0, 1.0)
    if y.size == 0:
        return 0.0
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(
    y_bin: np.ndarray,
    risk_scores: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, ReliabilityCurve]:
    """Compute uniform-bin Expected Calibration Error (ECE) and reliability curve."""
    y = np.asarray(y_bin, dtype=np.float64)
    p = np.clip(np.asarray(risk_scores, dtype=np.float64), 0.0, 1.0)
    if y.size == 0:
        return 0.0, ReliabilityCurve()

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    confs: list[float] = []
    accs: list[float] = []
    counts: list[int] = []
    total = float(y.size)

    for idx in range(n_bins):
        lo, hi = edges[idx], edges[idx + 1]
        mask = (p >= lo) & (p <= hi) if idx == n_bins - 1 else (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        counts.append(cnt)
        if cnt > 0:
            avg_conf = float(np.mean(p[mask]))
            avg_acc = float(np.mean(y[mask]))
            ece += (cnt / total) * abs(avg_acc - avg_conf)
            confs.append(round(avg_conf, 6))
            accs.append(round(avg_acc, 6))
        else:
            confs.append(round(float((lo + hi) * 0.5), 6))
            accs.append(0.0)

    return float(np.clip(ece, 0.0, 1.0)), ReliabilityCurve(
        bin_confidences=confs,
        bin_accuracies=accs,
        bin_counts=counts,
    )


class TemperatureScaler:
    """Single-parameter temperature scaling fitted by minimizing validation NLL."""

    def __init__(self, temperature: float = 1.0) -> None:
        self.temperature = float(max(temperature, 0.1))

    def fit(self, logits: np.ndarray, y_true: Sequence[int] | np.ndarray) -> float:
        """Fit optimal temperature ``T`` in ``[0.25, 10.0]`` on validation logits."""
        mat = np.asarray(logits, dtype=np.float64)
        y = np.asarray(y_true, dtype=np.int64)
        if mat.shape[0] == 0 or y.size == 0:
            self.temperature = 1.0
            return self.temperature

        def nll(temp: float) -> float:
            probs = _softmax(mat / max(temp, 0.1))
            chosen = np.clip(probs[np.arange(y.size), y], _EPS, 1.0)
            return float(-np.mean(np.log(chosen)))

        res = minimize_scalar(nll, bounds=(0.25, 10.0), method="bounded")
        self.temperature = round(float(res.x), 6) if res.success else 1.0
        return self.temperature

    def transform_logits(self, logits: np.ndarray) -> np.ndarray:
        """Apply temperature scaling and return calibrated probabilities."""
        mat = np.asarray(logits, dtype=np.float64)
        return _softmax(mat / max(self.temperature, 0.1))


class PlattCalibrator:
    """Monotonic 1D Platt (logistic) calibration over binary attack log-odds."""

    def __init__(self, a: float = 1.0, b: float = 0.0) -> None:
        self.a = float(a)
        self.b = float(b)

    @staticmethod
    def _risk_logits(proba: np.ndarray) -> np.ndarray:
        risk = np.clip(1.0 - proba[:, 0], _EPS, 1.0 - _EPS)
        return np.log(risk / (1.0 - risk))

    def fit(
        self,
        proba: np.ndarray,
        y_true: Sequence[int] | np.ndarray,
        reg: float = 1e-2,
    ) -> tuple[float, float]:
        """Fit monotonic logistic calibration ``sigmoid(a * logit + b)`` with ``a > 0``."""
        mat = np.asarray(proba, dtype=np.float64)
        y_bin = (np.asarray(y_true, dtype=np.int64) > 0).astype(np.float64)
        if mat.shape[0] == 0 or np.unique(y_bin).size < 2:
            self.a, self.b = 1.0, 0.0
            return self.a, self.b

        raw_logit = self._risk_logits(mat)

        def loss(params: np.ndarray) -> float:
            log_a, b = float(params[0]), float(params[1])
            a = float(np.exp(np.clip(log_a, -3.0, 3.0)))
            p = np.clip(_sigmoid(a * raw_logit + b), _EPS, 1.0 - _EPS)
            bce = -np.mean(y_bin * np.log(p) + (1.0 - y_bin) * np.log(1.0 - p))
            penalty = reg * ((a - 1.0) ** 2 + b**2)
            return float(bce + penalty)

        res = minimize(loss, x0=np.array([0.0, 0.0]), method="BFGS")
        if res.success or np.isfinite(res.x).all():
            self.a = round(float(np.exp(np.clip(res.x[0], -3.0, 3.0))), 6)
            self.b = round(float(np.clip(res.x[1], -10.0, 10.0)), 6)
        else:
            self.a, self.b = 1.0, 0.0
        return self.a, self.b

    def transform_proba(self, proba: np.ndarray) -> np.ndarray:
        """Apply monotonic Platt calibration to class probability matrix."""
        mat = np.asarray(proba, dtype=np.float64)
        if mat.shape[0] == 0:
            return mat
        raw_logit = self._risk_logits(mat)
        cal_risk = np.clip(_sigmoid(self.a * raw_logit + self.b), 0.0, 1.0)

        out = mat.copy()
        out[:, 0] = 1.0 - cal_risk
        if mat.shape[1] > 1:
            attack_mass = np.sum(mat[:, 1:], axis=1, keepdims=True)
            uniform = np.full(
                (mat.shape[0], mat.shape[1] - 1),
                1.0 / (mat.shape[1] - 1),
                dtype=np.float64,
            )
            ratios = np.where(
                attack_mass > _EPS, mat[:, 1:] / np.maximum(attack_mass, _EPS), uniform
            )
            out[:, 1:] = ratios * cal_risk[:, None]
        row_sums = np.maximum(np.sum(out, axis=1, keepdims=True), _EPS)
        return out / row_sums


def evaluate_posthoc_calibration(
    y_true_ids: Sequence[int] | np.ndarray,
    raw_proba: np.ndarray,
    cal_proba: np.ndarray,
    *,
    method: str,
    temperature: float | None = None,
    platt_a: float | None = None,
    platt_b: float | None = None,
    n_bins: int = 10,
) -> PostHocCalibrationReport:
    """Compare uncalibrated vs post-hoc calibrated probabilities on a split."""
    y_bin = (np.asarray(y_true_ids, dtype=np.int64) > 0).astype(np.int64)
    raw_risk = 1.0 - np.asarray(raw_proba, dtype=np.float64)[:, 0]
    cal_risk = 1.0 - np.asarray(cal_proba, dtype=np.float64)[:, 0]

    ece_b, curve_b = expected_calibration_error(y_bin, raw_risk, n_bins=n_bins)
    ece_a, curve_a = expected_calibration_error(y_bin, cal_risk, n_bins=n_bins)
    brier_b = brier_score(y_bin, raw_risk)
    brier_a = brier_score(y_bin, cal_risk)
    r01_b = recall_at_fpr(y_bin, raw_risk, target_fpr=0.001)
    r01_a = recall_at_fpr(y_bin, cal_risk, target_fpr=0.001)

    return PostHocCalibrationReport(
        method=method,
        temperature=temperature,
        platt_a=platt_a,
        platt_b=platt_b,
        ece_before=round(ece_b, 6),
        ece_after=round(ece_a, 6),
        brier_before=round(brier_b, 6),
        brier_after=round(brier_a, 6),
        r_at_0_1_before=round(r01_b, 6),
        r_at_0_1_after=round(r01_a, 6),
        curve_before=curve_b,
        curve_after=curve_a,
    )


def _eval_threshold(
    y_true: np.ndarray,
    probs: np.ndarray,
    risk_scores: np.ndarray,
    y_bin_true: np.ndarray,
    threshold: float,
    num_classes: int,
) -> tuple[float, float]:
    y_bin_pred = (risk_scores >= threshold).astype(np.int64)
    y_multi_pred = np.zeros_like(y_true)
    block_mask = y_bin_pred == 1
    if num_classes > 1 and np.any(block_mask):
        y_multi_pred[block_mask] = np.argmax(probs[block_mask, 1:], axis=1) + 1
    macro_f1 = float(
        f1_score(
            y_true,
            y_multi_pred,
            labels=list(range(num_classes)),
            average="macro",
            zero_division=0,
        )
    )
    neg_count = int(np.sum(y_bin_true == 0))
    fp = int(np.sum((y_bin_pred == 1) & (y_bin_true == 0)))
    fpr = (fp / neg_count) if neg_count > 0 else 0.0
    return macro_f1, fpr


def _threshold_for_max_fpr(
    y_bin_true: np.ndarray,
    risk_scores: np.ndarray,
    candidates: np.ndarray,
    max_fpr: float,
) -> float:
    neg_count = int(np.sum(y_bin_true == 0))
    if neg_count == 0:
        return 0.5
    for thr in sorted(float(c) for c in candidates):
        fp = int(np.sum((risk_scores >= thr) & (y_bin_true == 0)))
        if (fp / neg_count) <= max_fpr:
            return round(thr, 6)
    return 1.0


def calibrate_thresholds(
    y_true_ids: Sequence[int] | np.ndarray,
    proba: np.ndarray,
    classes: tuple[str, ...] = CLASSES,
) -> CalibrationResult:
    """Tune operating thresholds on validation predictions only."""
    y_true = np.asarray(y_true_ids, dtype=np.int64)
    probs = np.asarray(proba, dtype=np.float64)
    if y_true.size == 0 or probs.shape[0] == 0:
        return CalibrationResult()

    risk_scores = 1.0 - probs[:, 0]
    y_bin_true = (y_true > 0).astype(np.int64)
    num_classes = len(classes)

    default_f1, _ = _eval_threshold(y_true, probs, risk_scores, y_bin_true, 0.5, num_classes)

    grid = np.linspace(0.05, 0.95, 91)
    quantiles = np.unique(np.quantile(risk_scores, np.linspace(0.0, 1.0, 101)))
    candidates = np.unique(np.clip(np.concatenate([grid, quantiles, [0.5]]), 0.0, 1.0))

    best_thr = 0.5
    best_f1 = default_f1
    best_fpr = 1.0
    for thr_val in candidates:
        thr = float(thr_val)
        f1, fpr = _eval_threshold(y_true, probs, risk_scores, y_bin_true, thr, num_classes)
        if f1 > best_f1 + 1e-6 or (
            abs(f1 - best_f1) <= 1e-6
            and (
                fpr < best_fpr - 1e-6
                or (abs(fpr - best_fpr) <= 1e-6 and abs(thr - 0.5) < abs(best_thr - 0.5))
            )
        ):
            best_f1 = f1
            best_thr = thr
            best_fpr = fpr

    thr_0_1 = _threshold_for_max_fpr(y_bin_true, risk_scores, candidates, max_fpr=0.001)
    thr_1_0 = _threshold_for_max_fpr(y_bin_true, risk_scores, candidates, max_fpr=0.01)

    return CalibrationResult(
        threshold_macro_f1=round(best_thr, 6),
        threshold_fpr_0_1=thr_0_1,
        threshold_fpr_1_0=thr_1_0,
        val_macro_f1_default=round(default_f1, 6),
        val_macro_f1_tuned=round(best_f1, 6),
        val_fpr_at_tuned=round(best_fpr, 6),
    )
