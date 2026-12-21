"""Tests for two-stage CascadeDetector and black-box AdaptiveEvader / transfer."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from wafbench.models import (
    CascadeDetector,
    CharCnnBiGruDetector,
    ClassicalMLDetector,
    RuleRegexDetector,
    load_detector,
)
from wafbench.parsing import HttpRequestParser
from wafbench.redteam import AdaptiveEvader, run_transfer_benchmark
from wafbench.types import ParsedHttpRequest, Sample


def test_cascade_routing_stats_and_persistence(
    small_corpus: dict[str, list[Sample]],
    small_parsed_train: tuple[list[ParsedHttpRequest], list[int]],
    small_parsed_val: tuple[list[ParsedHttpRequest], list[int]],
    tmp_path: Path,
) -> None:
    x_tr, y_tr = small_parsed_train
    x_va, y_va = small_parsed_val

    s1 = ClassicalMLDetector(
        name="s1_lr",
        classifier_type="logistic_regression",
        max_word_features=600,
        max_char_features=1200,
    )
    s1.fit(x_tr, y_tr, val_requests=x_va, val_labels=y_va)

    s2 = CharCnnBiGruDetector(
        name="s2_cnn",
        max_len=96,
        embed_dim=16,
        conv_channels=16,
        gru_hidden=16,
        epochs=2,
        device="cpu",
        use_amp=False,
    )
    s2.fit(x_tr, y_tr, val_requests=x_va, val_labels=y_va)

    cascade = CascadeDetector(
        name="cascade_test",
        stage1=s1,
        stage2=s2,
        deep_canonicalize=True,
        use_onnx=False,
        max_escalation_rate=0.25,
    )
    stats = cascade.tune_gate(small_corpus["val"], max_escalation_rate=0.25, seed=42)
    assert "tau_low" in stats and "tau_high" in stats

    cascade.reset_stats()
    proba = cascade.predict_proba(x_va[:20])
    assert proba.shape == (20, 6)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-4)
    assert 0.0 <= cascade.escalation_rate <= 1.0
    assert cascade.total_scored == 20

    save_dir = tmp_path / "cascade_waf"
    cascade.save(save_dir)
    reloaded = load_detector(save_dir)
    assert isinstance(reloaded, CascadeDetector)
    reloaded_proba = reloaded.predict_proba(x_va[:10])
    assert np.allclose(proba[:10], reloaded_proba, atol=1e-4)


def test_adaptive_evader_determinism_and_budget_cap(
    small_corpus: dict[str, list[Sample]],
    parser: HttpRequestParser,
) -> None:
    rules = RuleRegexDetector(name="rules")
    attack = next(s for s in small_corpus["test"] if s.label == "sqli")
    evader = AdaptiveEvader(max_queries=15, max_depth=3, beam_width=3, seed=42)

    r1 = evader.evade_sample(rules, attack)
    r2 = evader.evade_sample(rules, attack)
    assert r1.evaded == r2.evaded
    assert r1.transform_chain == r2.transform_chain
    assert r1.queries_used <= 15
    assert r1.depth <= 3
    assert r1.evaded is True
    assert r1.final_risk < r1.threshold
    assert parser.parse(r1.evaded_raw_http).method == attack.request.method


def test_transfer_benchmark_matrix_bounds(small_corpus: dict[str, list[Sample]]) -> None:
    r1 = RuleRegexDetector(name="rules_a")
    r2 = RuleRegexDetector(name="rules_b", benign_bias=1.8)
    report = run_transfer_benchmark(
        [r1, r2],
        small_corpus["test"],
        max_queries=12,
        max_depth=3,
        samples_per_family=2,
        seed=42,
    )
    assert report.models == ["rules_a", "rules_b"]
    raw = np.asarray(report.raw_transfer_matrix)
    can = np.asarray(report.canonicalized_transfer_matrix)
    assert raw.shape == (2, 2)
    assert can.shape == (2, 2)
    assert np.all((raw >= 0.0) & (raw <= 1.0))
    assert np.all((can >= 0.0) & (can <= 1.0))
