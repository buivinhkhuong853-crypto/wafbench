"""Tests for evaluation metrics, plots, and report generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from wafbench.eval import (
    BenchmarkHarness,
    compute_classification_metrics,
    compute_robustness_drop,
    generate_all_plots,
    generate_latex_table,
    generate_markdown_report,
    recall_at_fpr,
)
from wafbench.models import RuleRegexDetector
from wafbench.types import CLASSES, Sample


def test_recall_at_fpr_exact() -> None:
    y_bin = np.array([0] * 1000 + [1] * 100)
    scores = np.concatenate(
        [
            np.linspace(0.0, 0.5, 1000),
            np.concatenate([np.full(60, 0.8), np.full(40, 0.2)]),
        ]
    )
    rec_0_1 = recall_at_fpr(y_bin, scores, target_fpr=0.001)
    assert abs(rec_0_1 - 0.6) < 1e-6


def test_compute_classification_metrics_and_drop() -> None:
    y_true = np.array([0, 0, 1, 2, 3, 4, 5])
    proba = np.full((7, len(CLASSES)), 0.02, dtype=np.float64)
    for idx, cls_id in enumerate(y_true):
        proba[idx, cls_id] = 0.90
    metrics = compute_classification_metrics(y_true, proba, level=0, threshold=0.5)
    assert metrics.f1 == 1.0
    assert metrics.macro_f1 == 1.0
    assert metrics.roc_auc == 1.0
    assert len(metrics.confusion_matrix) == len(CLASSES)
    assert compute_robustness_drop(0.95, 0.72) == 0.23


def test_harness_generates_reports_and_plots(
    small_corpus: dict[str, list[Sample]],
    tmp_path: Path,
) -> None:
    detector = RuleRegexDetector(name="rules_test")
    harness = BenchmarkHarness(latency_runs=15, latency_warmup=3, batch_size=8, seed=42)
    summary = harness.run([detector], small_corpus["test"], output_dir=tmp_path)

    assert (tmp_path / "benchmark_results.json").exists()
    md_text = generate_markdown_report(summary, tmp_path / "report.md")
    tex_text = generate_latex_table(summary, tmp_path / "table.tex")
    plots = generate_all_plots(summary.detectors, tmp_path / "figs")

    assert "rules_test" in md_text
    assert r"\toprule" in tex_text
    for plot_path in plots.values():
        assert plot_path.exists()
        assert plot_path.stat().st_size > 1000
