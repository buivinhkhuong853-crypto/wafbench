"""Shared data models, constants, and schemas for WAFBench."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

CLASSES: tuple[str, ...] = ("benign", "sqli", "xss", "ssrf", "path_traversal", "cmdi")
ATTACK_CLASSES: tuple[str, ...] = ("sqli", "xss", "ssrf", "path_traversal", "cmdi")
LABEL_TO_ID: dict[str, int] = {label: idx for idx, label in enumerate(CLASSES)}
ID_TO_LABEL: dict[int, str] = {idx: label for idx, label in enumerate(CLASSES)}

SplitName = Literal["train", "val", "test"]
Verdict = Literal["allow", "block"]


class RawHttpRequest(BaseModel):
    """Structured representation of a raw HTTP request before canonicalization."""

    method: str = "GET"
    path: str = "/"
    query: str = ""
    http_version: str = "HTTP/1.1"
    headers: dict[str, str] = Field(default_factory=dict)
    body: str = ""

    def to_wire_text(self) -> str:
        """Render the request as an HTTP/1.1 message string."""
        target = f"{self.path}?{self.query}" if self.query else self.path
        lines = [f"{self.method} {target} {self.http_version}"]
        for key, value in self.headers.items():
            lines.append(f"{key}: {value}")
        lines.append("")
        lines.append(self.body)
        return "\r\n".join(lines)


class CanonicalizationResult(BaseModel):
    """Output and telemetry from text canonicalization."""

    text: str
    url_decode_passes: int = 0
    unicode_changed: bool = False
    html_entity_changed: bool = False
    null_byte_count: int = 0
    surrogates_stripped: int = 0


class ParsedHttpRequest(BaseModel):
    """Canonicalized HTTP request fields and parser anomaly flags."""

    method: str = "GET"
    path: str = "/"
    raw_query: str = ""
    query_params: dict[str, list[str]] = Field(default_factory=dict)
    http_version: str = "HTTP/1.1"
    headers: dict[str, str] = Field(default_factory=dict)
    cookies: dict[str, str] = Field(default_factory=dict)
    content_type: str = ""
    body: str = ""
    raw_text: str = ""
    canonical_text: str = ""
    anomalies: list[str] = Field(default_factory=list)


class Sample(BaseModel):
    """Labeled benchmark sample with provenance metadata for leakage checks."""

    sample_id: str
    request: RawHttpRequest
    label: str
    label_id: int
    template_id: str
    split: SplitName
    source: str = "synthetic"
    obfuscation_level: int = 0
    transforms: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class TokenHighlight(BaseModel):
    """Character span inside a request contributing to a detector verdict."""

    start: int
    end: int
    text: str
    weight: float
    reason: str


class Prediction(BaseModel):
    """Unified prediction returned by all detectors."""

    verdict: Verdict
    attack_family: str
    risk_score: float
    predicted_label_id: int
    class_probabilities: dict[str, float]
    latency_ms: float = 0.0
    highlights: list[TokenHighlight] = Field(default_factory=list)
    anomalies: list[str] = Field(default_factory=list)


class LevelMetrics(BaseModel):
    """Classification metrics evaluated at a single obfuscation level."""

    level: int
    num_samples: int
    precision: float
    recall: float
    f1: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    roc_auc: float
    recall_at_fpr_0_1: float
    recall_at_fpr_1_0: float
    per_class_f1: dict[str, float]
    confusion_matrix: list[list[int]]
    fpr_curve: list[float] = Field(default_factory=list)
    tpr_curve: list[float] = Field(default_factory=list)


class LatencyMetrics(BaseModel):
    """Latency percentiles, throughput, and footprint for a device."""

    device: str
    num_runs: int
    batch_size: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    mean_ms: float
    single_req_per_sec: float
    batch_req_per_sec: float
    footprint_mb: float
    parameter_count: int


class CalibrationResult(BaseModel):
    """Validation-tuned operating thresholds and reference metrics."""

    threshold_macro_f1: float = 0.5
    threshold_fpr_0_1: float = 0.5
    threshold_fpr_1_0: float = 0.5
    val_macro_f1_default: float = 0.0
    val_macro_f1_tuned: float = 0.0
    val_fpr_at_tuned: float = 0.0


class ReliabilityCurve(BaseModel):
    """Reliability diagram bins comparing predicted risk vs empirical frequency."""

    bin_confidences: list[float] = Field(default_factory=list)
    bin_accuracies: list[float] = Field(default_factory=list)
    bin_counts: list[int] = Field(default_factory=list)


class PostHocCalibrationReport(BaseModel):
    """Before vs after post-hoc probability calibration summary."""

    method: str
    temperature: float | None = None
    platt_a: float | None = None
    platt_b: float | None = None
    ece_before: float
    ece_after: float
    brier_before: float
    brier_after: float
    r_at_0_1_before: float
    r_at_0_1_after: float
    curve_before: ReliabilityCurve
    curve_after: ReliabilityCurve


class ConfidenceInterval(BaseModel):
    """Point estimate with percentile bootstrap confidence interval."""

    point: float
    ci_low: float
    ci_high: float


class BootstrapMetrics(BaseModel):
    """Stratified bootstrap 95% confidence intervals for core metrics."""

    n_bootstrap: int
    macro_f1: ConfidenceInterval
    binary_f1: ConfidenceInterval
    roc_auc: ConfidenceInterval
    recall_at_fpr_0_1: ConfidenceInterval


class McNemarResult(BaseModel):
    """Paired McNemar significance test between two binary detectors."""

    model_a: str
    model_b: str
    level: str
    n01_a_wrong_b_right: int
    n10_a_right_b_wrong: int
    chi2: float
    p_value: float
    significant_at_0_05: bool


class EvasionResult(BaseModel):
    """Single black-box adaptive evasion attempt result."""

    sample_id: str
    family: str
    initial_risk: float
    final_risk: float
    threshold: float
    initially_blocked: bool = True
    evaded: bool
    queries_used: int
    depth: int
    transform_chain: list[str] = Field(default_factory=list)
    original_raw_http: str
    evaded_raw_http: str


class RedTeamSummary(BaseModel):
    """Aggregated adaptive evasion Attack Success Rate (ASR) for one target."""

    target_name: str
    samples_tested: int
    initially_blocked: int
    evaded_count: int
    asr: float
    mean_queries: float
    mean_depth: float


class TransferMatrixReport(BaseModel):
    """Cross-model adversarial transferability benchmark report."""

    models: list[str]
    budget: int
    max_depth: int
    samples_per_model: int
    per_model_asr: dict[str, RedTeamSummary]
    raw_transfer_matrix: list[list[float]]
    canonicalized_transfer_matrix: list[list[float]]


class BatchLatencyPoint(BaseModel):
    """Latency and throughput metrics measured at a specific batch size."""

    batch_size: int
    device: str
    runtime: str = "pytorch"
    p50_ms: float
    p95_ms: float
    p99_ms: float
    per_request_p50_ms: float
    per_request_p95_ms: float
    throughput_req_per_sec: float


class AblationEntry(BaseModel):
    """Evaluation trace for a single detector variant inside an ablation study."""

    detector_name: str
    variant: str
    calibrated_threshold: float = 0.5
    levels: dict[str, LevelMetrics]
    robustness_drop_macro_f1: float
    robustness_drop_binary_f1: float


class AblationReport(BaseModel):
    """Collection of canonicalization and adversarial-training ablation results."""

    ablation_a_canonicalization: list[AblationEntry] = Field(default_factory=list)
    ablation_b_adv_training: list[AblationEntry] = Field(default_factory=list)


class DetectorEvalResult(BaseModel):
    """Full benchmark evaluation results for a single detector."""

    detector_name: str
    model_type: str
    device_trained: str
    parameter_count: int
    footprint_mb: float
    calibrated_threshold: float = 0.5
    calibration: CalibrationResult | None = None
    posthoc_calibration: PostHocCalibrationReport | None = None
    bootstrap_l0: BootstrapMetrics | None = None
    bootstrap_l3: BootstrapMetrics | None = None
    escalation_rate: float | None = None
    levels: dict[str, LevelMetrics]
    robustness_drop_macro_f1: float
    robustness_drop_binary_f1: float
    latency_cpu: LatencyMetrics
    latency_gpu: LatencyMetrics | None = None
    batch_scaling: list[BatchLatencyPoint] = Field(default_factory=list)


class BenchmarkSummary(BaseModel):
    """Top-level serializable summary produced by BenchmarkHarness."""

    version: str = "3.0.0"
    created_at: str
    dataset_dir: str
    test_size: int
    benign_count: int
    attack_count: int
    threshold: float
    hardware: dict[str, Any]
    classes: list[str] = Field(default_factory=lambda: list(CLASSES))
    detectors: list[DetectorEvalResult]
    ablations: AblationReport | None = None
    mcnemar_tests: list[McNemarResult] = Field(default_factory=list)
    transfer_report: TransferMatrixReport | None = None
