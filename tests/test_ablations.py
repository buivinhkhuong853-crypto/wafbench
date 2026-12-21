"""Tests for adversarial training augmentation, ablations, batch scaling, and ONNX."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from wafbench.data import assert_zero_template_leakage, build_adversarial_train_set
from wafbench.eval import (
    profile_batch_scaling,
    profile_onnx_batch_scaling,
    run_canonicalization_ablation,
)
from wafbench.models import (
    CharCnnBiGruDetector,
    RuleRegexDetector,
    TinyTransformerDetector,
)
from wafbench.models.onnx_export import (
    ONNXRUNTIME_AVAILABLE,
    OnnxRuntimeSessionWrapper,
    export_detector_to_onnx,
)
from wafbench.types import ParsedHttpRequest, Sample


def test_adversarial_train_preserves_zero_leakage_and_excludes_l3(
    small_corpus: dict[str, list[Sample]],
) -> None:
    adv = build_adversarial_train_set(small_corpus["train"], levels=(1, 2), seed=42)
    assert len(adv) > len(small_corpus["train"])
    assert all(s.obfuscation_level in (0, 1, 2) for s in adv)
    assert_zero_template_leakage(adv, small_corpus["val"], small_corpus["test"])

    with pytest.raises(ValueError, match="levels 1 and 2"):
        build_adversarial_train_set(small_corpus["train"], levels=(3,))


def test_canonicalization_ablation_recovers_l3_rules(
    small_corpus: dict[str, list[Sample]],
) -> None:
    rules = RuleRegexDetector(name="rules")
    entries = run_canonicalization_ablation(
        [rules],
        small_corpus["test"],
        target_names=("rules",),
        seed=42,
    )
    by_variant = {e.variant: e for e in entries}
    assert "raw" in by_variant and "canonicalized" in by_variant
    assert by_variant["canonicalized"].levels["L3"].macro_f1 > (
        by_variant["raw"].levels["L3"].macro_f1
    )


def test_batch_scaling_profiler_returns_all_sizes(
    small_parsed_val: tuple[list[ParsedHttpRequest], list[int]],
) -> None:
    x_val, _ = small_parsed_val
    rules = RuleRegexDetector(name="rules")
    points = profile_batch_scaling(
        rules,
        x_val[:16],
        batch_sizes=(1, 8, 32, 64),
        num_runs=4,
        warmup=1,
        device="cpu",
    )
    assert [p.batch_size for p in points] == [1, 8, 32, 64]
    assert all(p.throughput_req_per_sec > 0.0 for p in points)
    assert all(p.per_request_p95_ms > 0.0 for p in points)


@pytest.mark.skipif(not ONNXRUNTIME_AVAILABLE, reason="onnxruntime not installed")
@pytest.mark.parametrize("model_kind", ["char_cnn", "tiny_transformer"])
def test_onnx_export_parity_and_scaling(
    model_kind: str,
    small_parsed_val: tuple[list[ParsedHttpRequest], list[int]],
    tmp_path: Path,
) -> None:
    x_val, _ = small_parsed_val
    detector: CharCnnBiGruDetector | TinyTransformerDetector
    if model_kind == "char_cnn":
        detector = CharCnnBiGruDetector(
            name="cnn_onnx",
            max_len=64,
            embed_dim=16,
            conv_channels=16,
            gru_hidden=16,
            device="cpu",
            use_amp=False,
        )
    else:
        detector = TinyTransformerDetector(
            name="tx_onnx",
            max_len=64,
            d_model=32,
            nhead=4,
            num_layers=1,
            dim_feedforward=64,
            device="cpu",
            use_amp=False,
        )

    probe = x_val[:6]
    pt_proba = detector.predict_proba(probe)
    onnx_path = export_detector_to_onnx(detector, tmp_path / f"{model_kind}.onnx")
    assert onnx_path.exists() and onnx_path.stat().st_size > 1000

    wrapper = OnnxRuntimeSessionWrapper(onnx_path, max_len=64)
    ort_proba = wrapper.predict_proba(probe)
    assert np.allclose(pt_proba, ort_proba, atol=1e-4)

    pts = profile_onnx_batch_scaling(
        detector,
        probe,
        onnx_path,
        batch_sizes=(1, 8),
        num_runs=3,
        warmup=1,
    )
    assert len(pts) == 2
    assert all(p.runtime == "onnxruntime" for p in pts)
