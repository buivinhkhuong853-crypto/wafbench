"""End-to-end benchmark harness: calibration, cascade, ablations, stats, red-team."""

from __future__ import annotations

import platform
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from wafbench.eval.ablations import (
    run_adversarial_training_ablation,
    run_canonicalization_ablation,
)
from wafbench.eval.calibration import evaluate_posthoc_calibration
from wafbench.eval.latency import (
    profile_batch_scaling,
    profile_latency,
    profile_onnx_batch_scaling,
)
from wafbench.eval.metrics import compute_classification_metrics, compute_robustness_drop
from wafbench.eval.plots import generate_all_plots
from wafbench.eval.reporting import generate_latex_table, generate_markdown_report
from wafbench.eval.stats import bootstrap_confidence_intervals, mcnemar_test
from wafbench.models.base import BaseDetector
from wafbench.models.cascade import CascadeDetector
from wafbench.models.char_cnn import CharCnnBiGruDetector
from wafbench.models.onnx_export import ONNXRUNTIME_AVAILABLE
from wafbench.models.transformer import TinyTransformerDetector
from wafbench.obfuscation import ObfuscationLevel, ObfuscationPipeline
from wafbench.parsing import HttpRequestParser
from wafbench.redteam import run_transfer_benchmark
from wafbench.types import (
    AblationReport,
    BatchLatencyPoint,
    BenchmarkSummary,
    DetectorEvalResult,
    LevelMetrics,
    McNemarResult,
    ParsedHttpRequest,
    Sample,
    TransferMatrixReport,
)


class BenchmarkHarness:
    """Evaluates multiple detectors on clean and adversarially obfuscated splits."""

    def __init__(
        self,
        *,
        parser: HttpRequestParser | None = None,
        pipeline: ObfuscationPipeline | None = None,
        threshold: float = 0.5,
        use_calibrated_thresholds: bool = True,
        latency_runs: int = 200,
        latency_warmup: int = 20,
        batch_size: int = 32,
        batch_sizes: Sequence[int] = (1, 8, 32, 64),
        run_batch_scaling: bool = True,
        run_onnx: bool = True,
        run_ablations: bool = False,
        run_bootstrap: bool = False,
        bootstrap_iters: int = 1000,
        run_redteam: bool = False,
        redteam_budget: int = 40,
        redteam_depth: int = 4,
        redteam_samples_per_family: int = 8,
        seed: int = 42,
    ) -> None:
        self.parser = parser or HttpRequestParser()
        self.pipeline = pipeline or ObfuscationPipeline()
        self.threshold = threshold
        self.use_calibrated_thresholds = use_calibrated_thresholds
        self.latency_runs = latency_runs
        self.latency_warmup = latency_warmup
        self.batch_size = batch_size
        self.batch_sizes = tuple(batch_sizes)
        self.run_batch_scaling = run_batch_scaling
        self.run_onnx = run_onnx
        self.run_ablations = run_ablations
        self.run_bootstrap = run_bootstrap
        self.bootstrap_iters = bootstrap_iters
        self.run_redteam = run_redteam
        self.redteam_budget = redteam_budget
        self.redteam_depth = redteam_depth
        self.redteam_samples_per_family = redteam_samples_per_family
        self.seed = seed

    def _build_level_requests(
        self,
        samples: Sequence[Sample],
        level: ObfuscationLevel,
    ) -> list[ParsedHttpRequest]:
        parsed: list[ParsedHttpRequest] = []
        for idx, sample in enumerate(samples):
            if sample.label == "benign" or level == ObfuscationLevel.L0:
                req = sample.request
            else:
                req, _ = self.pipeline.mutate_request(
                    sample.request,
                    level=level,
                    seed=self.seed + idx * 31 + int(level) * 1009,
                    family=sample.label,
                )
            parsed.append(self.parser.parse(req))
        return parsed

    @staticmethod
    def _hardware_info() -> dict[str, Any]:
        return {
            "cpu": platform.processor() or platform.machine(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
            "onnxruntime_available": ONNXRUNTIME_AVAILABLE,
        }

    def run(
        self,
        detectors: Sequence[BaseDetector],
        test_samples: Sequence[Sample],
        *,
        output_dir: str | Path,
        dataset_dir: str = "data/corpus",
        train_samples: Sequence[Sample] | None = None,
        val_samples: Sequence[Sample] | None = None,
        docs_figures_dir: str | Path | None = None,
    ) -> BenchmarkSummary:
        """Execute full benchmark suite and write JSON, MD, LaTeX, and PNG artifacts."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        y_true = np.asarray([s.label_id for s in test_samples], dtype=np.int64)
        y_bin = (y_true > 0).astype(np.int64)

        level_requests: dict[str, list[ParsedHttpRequest]] = {}
        for level in (
            ObfuscationLevel.L0,
            ObfuscationLevel.L1,
            ObfuscationLevel.L2,
            ObfuscationLevel.L3,
        ):
            level_requests[f"L{int(level)}"] = self._build_level_requests(test_samples, level)

        onnx_dir = out / "onnx"
        results: list[DetectorEvalResult] = []
        bin_preds_l0: dict[str, np.ndarray] = {}
        bin_preds_l3: dict[str, np.ndarray] = {}

        for detector in detectors:
            trained_device = detector.device_info()
            eff_threshold = (
                detector.calibrated_threshold if self.use_calibrated_thresholds else self.threshold
            )
            if isinstance(detector, CascadeDetector):
                detector.reset_stats()

            level_metrics: dict[str, LevelMetrics] = {}
            l0_probas = None
            l3_probas = None
            for level_key, parsed_reqs in level_requests.items():
                level_int = int(level_key[1:])
                probas = detector.predict_proba(parsed_reqs)
                if level_key == "L0":
                    l0_probas = probas
                    bin_preds_l0[detector.name] = (1.0 - probas[:, 0] >= eff_threshold).astype(
                        np.int64
                    )
                elif level_key == "L3":
                    l3_probas = probas
                    bin_preds_l3[detector.name] = (1.0 - probas[:, 0] >= eff_threshold).astype(
                        np.int64
                    )
                level_metrics[level_key] = compute_classification_metrics(
                    y_true,
                    probas,
                    level=level_int,
                    threshold=eff_threshold,
                    classes=detector.classes,
                )

            esc_rate: float | None = None
            if isinstance(detector, CascadeDetector):
                esc_rate = round(detector.escalation_rate, 6)

            posthoc_rep = None
            if l0_probas is not None and detector.posthoc_method in ("temperature", "platt"):
                raw_l0 = detector.predict_proba_raw(level_requests["L0"])
                posthoc_rep = evaluate_posthoc_calibration(
                    y_true,
                    raw_l0,
                    l0_probas,
                    method=detector.posthoc_method,
                    temperature=detector.temperature,
                    platt_a=detector.platt_a,
                    platt_b=detector.platt_b,
                )

            boot_l0 = None
            boot_l3 = None
            if self.run_bootstrap and l0_probas is not None and l3_probas is not None:
                boot_l0 = bootstrap_confidence_intervals(
                    y_true,
                    l0_probas,
                    threshold=eff_threshold,
                    n_bootstrap=self.bootstrap_iters,
                    seed=self.seed,
                    classes=detector.classes,
                )
                boot_l3 = bootstrap_confidence_intervals(
                    y_true,
                    l3_probas,
                    threshold=eff_threshold,
                    n_bootstrap=self.bootstrap_iters,
                    seed=self.seed + 1,
                    classes=detector.classes,
                )

            cpu_latency = profile_latency(
                detector,
                level_requests["L0"],
                num_runs=self.latency_runs,
                warmup=self.latency_warmup,
                batch_size=self.batch_size,
                device="cpu",
            )

            gpu_latency = None
            is_neural = isinstance(detector, (CharCnnBiGruDetector, TinyTransformerDetector))
            if torch.cuda.is_available() and is_neural:
                gpu_latency = profile_latency(
                    detector,
                    level_requests["L0"],
                    num_runs=self.latency_runs,
                    warmup=self.latency_warmup,
                    batch_size=self.batch_size,
                    device="cuda",
                )

            scaling_points: list[BatchLatencyPoint] = []
            if self.run_batch_scaling and (is_neural or detector.name == "tfidf_lgbm"):
                scaling_points.extend(
                    profile_batch_scaling(
                        detector,
                        level_requests["L0"],
                        batch_sizes=self.batch_sizes,
                        num_runs=max(10, min(35, self.latency_runs // 4)),
                        warmup=min(6, max(2, self.latency_warmup // 3)),
                        device="cpu",
                        runtime="pytorch" if is_neural else "cpu",
                    )
                )
                if torch.cuda.is_available() and is_neural:
                    scaling_points.extend(
                        profile_batch_scaling(
                            detector,
                            level_requests["L0"],
                            batch_sizes=self.batch_sizes,
                            num_runs=max(10, min(35, self.latency_runs // 4)),
                            warmup=min(6, max(2, self.latency_warmup // 3)),
                            device="cuda",
                            runtime="pytorch",
                        )
                    )
                if (
                    self.run_onnx
                    and ONNXRUNTIME_AVAILABLE
                    and isinstance(detector, (CharCnnBiGruDetector, TinyTransformerDetector))
                ):
                    onnx_path = onnx_dir / f"{detector.name}.onnx"
                    scaling_points.extend(
                        profile_onnx_batch_scaling(
                            detector,
                            level_requests["L0"],
                            onnx_path,
                            batch_sizes=self.batch_sizes,
                            num_runs=max(10, min(35, self.latency_runs // 4)),
                            warmup=min(6, max(2, self.latency_warmup // 3)),
                        )
                    )

            drop_macro = compute_robustness_drop(
                level_metrics["L0"].macro_f1,
                level_metrics["L3"].macro_f1,
            )
            drop_bin = compute_robustness_drop(
                level_metrics["L0"].f1,
                level_metrics["L3"].f1,
            )

            results.append(
                DetectorEvalResult(
                    detector_name=detector.name,
                    model_type=detector.model_type,
                    device_trained=trained_device,
                    parameter_count=detector.parameter_count(),
                    footprint_mb=round(detector.footprint_mb(), 4),
                    calibrated_threshold=round(eff_threshold, 6),
                    calibration=detector.calibration,
                    posthoc_calibration=posthoc_rep,
                    bootstrap_l0=boot_l0,
                    bootstrap_l3=boot_l3,
                    escalation_rate=esc_rate,
                    levels=level_metrics,
                    robustness_drop_macro_f1=drop_macro,
                    robustness_drop_binary_f1=drop_bin,
                    latency_cpu=cpu_latency,
                    latency_gpu=gpu_latency,
                    batch_scaling=scaling_points,
                )
            )

        # Paired McNemar significance tests: cascade_waf vs best standalone baseline.
        mcnemar_results: list[McNemarResult] = []
        cascade_det = next((d for d in detectors if d.model_type == "cascade"), None)
        ref_baseline = next(
            (d for d in detectors if d.name == "tfidf_lgbm"),
            next((d for d in detectors if d.model_type != "cascade"), None),
        )
        if cascade_det is not None and ref_baseline is not None and ref_baseline is not cascade_det:
            mcnemar_results.append(
                mcnemar_test(
                    y_bin,
                    bin_preds_l0[ref_baseline.name],
                    bin_preds_l0[cascade_det.name],
                    model_a=ref_baseline.name,
                    model_b=cascade_det.name,
                    level="L0",
                )
            )
            mcnemar_results.append(
                mcnemar_test(
                    y_bin,
                    bin_preds_l3[ref_baseline.name],
                    bin_preds_l3[cascade_det.name],
                    model_a=ref_baseline.name,
                    model_b=cascade_det.name,
                    level="L3",
                )
            )

        # Optional Ablation A and Ablation B (exclude cascade from stage cloning).
        base_detectors = [d for d in detectors if d.model_type != "cascade"]
        ablations: AblationReport | None = None
        if self.run_ablations:
            abl_a = run_canonicalization_ablation(
                base_detectors,
                test_samples,
                pipeline=self.pipeline,
                use_calibrated=self.use_calibrated_thresholds,
                fixed_threshold=self.threshold,
                seed=self.seed,
            )
            abl_b = []
            if train_samples and val_samples:
                abl_b = run_adversarial_training_ablation(
                    train_samples,
                    val_samples,
                    test_samples,
                    base_detectors,
                    adv_models_dir=out / "adv_models",
                    pipeline=self.pipeline,
                    use_calibrated=self.use_calibrated_thresholds,
                    fixed_threshold=self.threshold,
                    seed=self.seed,
                )
            ablations = AblationReport(
                ablation_a_canonicalization=abl_a,
                ablation_b_adv_training=abl_b,
            )

        # Optional Black-Box Adaptive Red-Teamer transferability benchmark.
        transfer_report: TransferMatrixReport | None = None
        if self.run_redteam:
            rt_names = ("rules", "tfidf_lgbm", "char_cnn", "tiny_transformer", "cascade_waf")
            rt_dets = [d for d in detectors if d.name in rt_names]
            if not rt_dets:
                rt_dets = list(detectors)
            transfer_report = run_transfer_benchmark(
                rt_dets,
                test_samples,
                max_queries=self.redteam_budget,
                max_depth=self.redteam_depth,
                samples_per_family=self.redteam_samples_per_family,
                seed=self.seed,
            )

        benign_count = int(np.sum(y_true == 0))
        attack_count = int(np.sum(y_true > 0))
        summary = BenchmarkSummary(
            created_at=datetime.now(UTC).isoformat(),
            dataset_dir=dataset_dir,
            test_size=len(test_samples),
            benign_count=benign_count,
            attack_count=attack_count,
            threshold=self.threshold,
            hardware=self._hardware_info(),
            detectors=results,
            ablations=ablations,
            mcnemar_tests=mcnemar_results,
            transfer_report=transfer_report,
        )

        (out / "benchmark_results.json").write_text(
            summary.model_dump_json(indent=2),
            encoding="utf-8",
        )
        generate_markdown_report(summary, out / "benchmark_report.md")
        generate_latex_table(summary, out / "benchmark_table.tex")
        generate_all_plots(
            results,
            out / "figures",
            ablations=ablations,
            transfer_report=transfer_report,
            docs_figures_dir=docs_figures_dir,
        )
        return summary
