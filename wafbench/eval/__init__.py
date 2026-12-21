"""Evaluation harness, calibration, ablations, latency/ONNX profiling, and reporting."""

from wafbench.eval.ablations import (
    run_adversarial_training_ablation,
    run_canonicalization_ablation,
)
from wafbench.eval.calibration import (
    PlattCalibrator,
    TemperatureScaler,
    brier_score,
    calibrate_thresholds,
    evaluate_posthoc_calibration,
    expected_calibration_error,
)
from wafbench.eval.explain import sliding_window_occlusion_saliency
from wafbench.eval.harness import BenchmarkHarness
from wafbench.eval.latency import (
    profile_batch_scaling,
    profile_latency,
    profile_onnx_batch_scaling,
)
from wafbench.eval.metrics import (
    compute_classification_metrics,
    compute_robustness_drop,
    recall_at_fpr,
)
from wafbench.eval.plots import (
    generate_all_plots,
    plot_ablation_robustness,
    plot_batch_scaling,
    plot_cascade_pareto,
    plot_evasion_transfer_matrix,
    plot_latency_vs_f1,
    plot_obfuscation_degradation,
    plot_reliability_diagrams,
    plot_roc_curves,
)
from wafbench.eval.reporting import generate_latex_table, generate_markdown_report
from wafbench.eval.stats import bootstrap_confidence_intervals, mcnemar_test

__all__ = [
    "BenchmarkHarness",
    "PlattCalibrator",
    "TemperatureScaler",
    "bootstrap_confidence_intervals",
    "brier_score",
    "calibrate_thresholds",
    "compute_classification_metrics",
    "compute_robustness_drop",
    "evaluate_posthoc_calibration",
    "expected_calibration_error",
    "generate_all_plots",
    "generate_latex_table",
    "generate_markdown_report",
    "mcnemar_test",
    "plot_ablation_robustness",
    "plot_batch_scaling",
    "plot_cascade_pareto",
    "plot_evasion_transfer_matrix",
    "plot_latency_vs_f1",
    "plot_obfuscation_degradation",
    "plot_reliability_diagrams",
    "plot_roc_curves",
    "profile_batch_scaling",
    "profile_latency",
    "profile_onnx_batch_scaling",
    "recall_at_fpr",
    "run_adversarial_training_ablation",
    "run_canonicalization_ablation",
    "sliding_window_occlusion_saliency",
]
