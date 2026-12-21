"""Tests for Temperature/Platt calibration, ECE, Brier, bootstrap CIs, McNemar, occlusion."""

from __future__ import annotations

import numpy as np

from wafbench.eval import (
    PlattCalibrator,
    TemperatureScaler,
    bootstrap_confidence_intervals,
    brier_score,
    evaluate_posthoc_calibration,
    expected_calibration_error,
    mcnemar_test,
    sliding_window_occlusion_saliency,
)
from wafbench.models import CharCnnBiGruDetector, RuleRegexDetector
from wafbench.parsing import HttpRequestParser
from wafbench.types import CLASSES, ParsedHttpRequest


def test_temperature_scaler_reduces_overconfidence_ece() -> None:
    rng = np.random.default_rng(42)
    y = rng.integers(0, len(CLASSES), size=300)
    # Create overconfident logits (scaled 6x with moderate noise).
    logits = rng.normal(0.0, 1.5, size=(300, len(CLASSES)))
    logits[np.arange(300), y] += 2.2
    overconfident = logits * 5.0

    def _softmax(x: np.ndarray) -> np.ndarray:
        s = x - np.max(x, axis=-1, keepdims=True)
        e = np.exp(s)
        return e / np.sum(e, axis=-1, keepdims=True)

    raw_proba = _softmax(overconfident)
    scaler = TemperatureScaler()
    temp = scaler.fit(overconfident, y)
    assert temp > 1.5
    cal_proba = scaler.transform_logits(overconfident)

    rep = evaluate_posthoc_calibration(
        y,
        raw_proba,
        cal_proba,
        method="temperature",
        temperature=temp,
    )
    assert 0.0 <= rep.ece_before <= 1.0
    assert 0.0 <= rep.ece_after <= 1.0
    assert rep.ece_after < rep.ece_before
    assert rep.brier_after <= rep.brier_before


def test_platt_calibrator_bounds_and_monotonicity() -> None:
    rng = np.random.default_rng(7)
    y = np.array([0] * 150 + [1] * 150)
    raw_proba = np.zeros((300, len(CLASSES)), dtype=np.float64)
    risk = np.clip(
        np.concatenate([rng.uniform(0.2, 0.65, 150), rng.uniform(0.45, 0.9, 150)]),
        0.01,
        0.99,
    )
    raw_proba[:, 0] = 1.0 - risk
    raw_proba[:, 1] = risk

    platt = PlattCalibrator()
    a, b = platt.fit(raw_proba, y)
    assert a > 0.0
    cal_proba = platt.transform_proba(raw_proba)
    assert np.all(cal_proba >= 0.0) and np.all(cal_proba <= 1.0)
    assert np.allclose(cal_proba.sum(axis=1), 1.0, atol=1e-5)

    ece, curve = expected_calibration_error((y > 0).astype(np.int64), 1.0 - cal_proba[:, 0])
    assert 0.0 <= ece <= 1.0
    assert sum(curve.bin_counts) == 300
    assert (
        brier_score((y > 0).astype(np.int64), 1.0 - cal_proba[:, 0])
        <= brier_score((y > 0).astype(np.int64), risk) + 0.02
    )
    assert isinstance(b, float)


def test_bootstrap_confidence_intervals_and_mcnemar() -> None:
    y_true = np.array([0] * 100 + [1] * 40 + [2] * 40)
    proba = np.full((180, len(CLASSES)), 0.05, dtype=np.float64)
    for i, c in enumerate(y_true):
        proba[i, c] = 0.75
    proba[:5, 0] = 0.2
    proba[:5, 1] = 0.6

    boot = bootstrap_confidence_intervals(y_true, proba, threshold=0.5, n_bootstrap=100, seed=42)
    assert boot.n_bootstrap == 100
    assert boot.macro_f1.ci_low <= boot.macro_f1.point <= boot.macro_f1.ci_high
    assert boot.roc_auc.ci_low <= boot.roc_auc.point <= boot.roc_auc.ci_high

    # Exact known McNemar cases.
    y_bin = np.array([1] * 30)
    pred_a = np.array([0] * 20 + [1] * 10)
    pred_b = np.array([1] * 20 + [0] * 2 + [1] * 8)
    sig = mcnemar_test(y_bin, pred_a, pred_b, model_a="a", model_b="b", level="L0")
    assert sig.n01_a_wrong_b_right == 20
    assert sig.n10_a_right_b_wrong == 2
    assert sig.p_value < 0.001
    assert sig.significant_at_0_05 is True

    same = mcnemar_test(
        np.array([1] * 10),
        np.array([0] * 5 + [1] * 5),
        np.array([1] * 5 + [0] * 5),
        model_a="a",
        model_b="b",
    )
    assert same.p_value == 1.0
    assert same.significant_at_0_05 is False


def test_sliding_window_occlusion_saliency(parser: HttpRequestParser) -> None:
    rules = RuleRegexDetector(name="rules")
    req = parser.parse(
        "GET /api/v1/search?q=1' UNION SELECT bench_col FROM bench_tbl -- HTTP/1.1\r\n"
        "Host: app.example.invalid\r\n\r\n"
    )
    hl = sliding_window_occlusion_saliency(rules, req, window_size=12, stride=6, top_k=3)
    assert len(hl) >= 1
    assert all(h.reason == "occlusion_saliency" for h in hl)

    cnn = CharCnnBiGruDetector(
        name="cnn_occ",
        max_len=96,
        embed_dim=16,
        conv_channels=16,
        gru_hidden=16,
        device="cpu",
        use_amp=False,
    )
    cnn_hl = sliding_window_occlusion_saliency(cnn, req, window_size=12, stride=6, top_k=3)
    assert isinstance(cnn_hl, list)
    assert isinstance(req, ParsedHttpRequest)
