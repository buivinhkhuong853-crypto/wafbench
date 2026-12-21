"""Tests for validation threshold calibration and persistence."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from wafbench.eval import calibrate_thresholds
from wafbench.models import ClassicalMLDetector, load_detector
from wafbench.types import CLASSES, ParsedHttpRequest


def test_calibrate_thresholds_improves_shifted_scores() -> None:
    # Construct synthetic scores where attacks score around 0.30-0.45 (missed at 0.50).
    y_true = np.array([0] * 1000 + [1] * 200)
    proba = np.zeros((1200, len(CLASSES)), dtype=np.float64)
    rng = np.random.default_rng(7)
    benign_risk = np.clip(rng.uniform(0.01, 0.22, size=1000), 0.0, 1.0)
    attack_risk = np.clip(rng.uniform(0.28, 0.48, size=200), 0.0, 1.0)
    risk = np.concatenate([benign_risk, attack_risk])
    proba[:, 0] = 1.0 - risk
    proba[:, 1] = risk

    cal = calibrate_thresholds(y_true, proba)
    assert cal.val_macro_f1_tuned > cal.val_macro_f1_default
    assert 0.20 <= cal.threshold_macro_f1 <= 0.32
    assert cal.threshold_fpr_0_1 >= cal.threshold_fpr_1_0


def test_calibrated_threshold_persists_across_save_load(
    small_parsed_train: tuple[list[ParsedHttpRequest], list[int]],
    small_parsed_val: tuple[list[ParsedHttpRequest], list[int]],
    tmp_path: Path,
) -> None:
    x_train, y_train = small_parsed_train
    x_val, y_val = small_parsed_val

    det = ClassicalMLDetector(
        name="tfidf_lr_cal",
        classifier_type="logistic_regression",
        max_word_features=800,
        max_char_features=1200,
    )
    stats = det.fit(x_train, y_train, val_requests=x_val, val_labels=y_val)
    assert "calibrated_threshold" in stats
    assert det.calibration is not None

    save_dir = tmp_path / "lr"
    det.save(save_dir)
    reloaded = load_detector(save_dir)
    assert abs(reloaded.calibrated_threshold - det.calibrated_threshold) < 1e-6
    assert reloaded.calibration is not None
