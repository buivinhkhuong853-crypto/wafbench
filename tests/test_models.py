"""Contract tests verifying unified BaseDetector API across all 6 detectors."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from wafbench.models import create_detector, load_detector
from wafbench.types import CLASSES, ParsedHttpRequest

_DETECTOR_CASES = [
    ("rules", "rules", {}),
    ("tfidf_lr", "classical", {"classifier_type": "logistic_regression"}),
    ("tfidf_svc", "classical", {"classifier_type": "linear_svc"}),
    ("tfidf_lgbm", "classical", {"classifier_type": "lightgbm"}),
    (
        "char_cnn",
        "char_cnn",
        {
            "max_len": 128,
            "embed_dim": 16,
            "conv_channels": 16,
            "gru_hidden": 16,
            "epochs": 2,
            "batch_size": 32,
            "device": "cpu",
            "use_amp": False,
        },
    ),
    (
        "tiny_transformer",
        "tiny_transformer",
        {
            "max_len": 128,
            "d_model": 32,
            "nhead": 4,
            "num_layers": 1,
            "dim_feedforward": 64,
            "epochs": 2,
            "batch_size": 32,
            "device": "cpu",
            "use_amp": False,
        },
    ),
]


@pytest.mark.parametrize(("name", "model_type", "params"), _DETECTOR_CASES)
def test_detector_contract_and_persistence(
    name: str,
    model_type: str,
    params: dict[str, object],
    small_parsed_train: tuple[list[ParsedHttpRequest], list[int]],
    small_parsed_val: tuple[list[ParsedHttpRequest], list[int]],
    tmp_path: Path,
) -> None:
    x_train, y_train = small_parsed_train
    x_val, y_val = small_parsed_val

    detector = create_detector(model_type, name=name, **params)
    stats = detector.fit(x_train, y_train, val_requests=x_val, val_labels=y_val)
    assert isinstance(stats, dict)

    probe = x_val[:6]
    proba = detector.predict_proba(probe)
    assert proba.shape == (6, len(CLASSES))
    assert np.all(proba >= 0.0) and np.all(proba <= 1.0)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-4)

    pred = detector.predict(probe[0], threshold=0.5, include_explanation=True)
    assert pred.verdict in ("allow", "block")
    assert pred.attack_family in CLASSES
    assert 0.0 <= pred.risk_score <= 1.0
    assert isinstance(pred.highlights, list)

    save_dir = tmp_path / name
    detector.save(save_dir)
    assert detector.parameter_count() > 0
    assert detector.footprint_mb() > 0.0

    reloaded = load_detector(save_dir)
    reloaded_proba = reloaded.predict_proba(probe)
    assert np.allclose(proba, reloaded_proba, atol=1e-4)
