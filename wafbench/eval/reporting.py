"""Markdown and LaTeX report generators from real benchmark outputs."""

from __future__ import annotations

from pathlib import Path

from wafbench.types import BenchmarkSummary


def _fmt_params(count: int) -> str:
    if count >= 1_000_000:
        return f"{count / 1_000_000:.2f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}K"
    return str(count)


def generate_markdown_report(summary: BenchmarkSummary, output_path: str | Path) -> str:
    """Render a comprehensive GFM benchmark report and save it to disk."""
    lines: list[str] = [
        f"# WAFBench Evaluation Report (v{summary.version})",
        "",
        f"- **Generated:** `{summary.created_at}`",
        f"- **Dataset:** `{summary.dataset_dir}` "
        f"({summary.test_size} test requests: {summary.benign_count} benign, "
        f"{summary.attack_count} attack)",
        f"- **Threshold Mode:** `validation-calibrated per model` "
        f"(fallback `{summary.threshold:.2f}`)",
        f"- **Hardware:** `{summary.hardware.get('cpu', 'unknown')}` | "
        f"GPU: `{summary.hardware.get('gpu', 'none')}` | "
        f"PyTorch: `{summary.hardware.get('torch', 'n/a')}`",
        "",
        "## 1. Clean Traffic Accuracy & Low-FPR Operating Points (L0)",
        "",
        "| Model | Thr (cal) | Precision | Recall | Binary F1 | Macro-F1 "
        "| ROC-AUC | R@FPR=0.1% | R@FPR=1.0% |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for det in summary.detectors:
        l0 = det.levels["L0"]
        lines.append(
            f"| `{det.detector_name}` | {det.calibrated_threshold:.3f} | {l0.precision:.4f} | "
            f"{l0.recall:.4f} | {l0.f1:.4f} | {l0.macro_f1:.4f} | {l0.roc_auc:.4f} | "
            f"{l0.recall_at_fpr_0_1:.4f} | {l0.recall_at_fpr_1_0:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Adversarial Obfuscation Robustness (L0 → L3)",
            "",
            "| Model | L0 Macro-F1 | L1 Macro-F1 | L2 Macro-F1 | L3 Macro-F1 "
            "| ΔF1 (Macro) | ΔF1 (Binary) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for det in summary.detectors:
        vals = [det.levels[k].macro_f1 for k in ("L0", "L1", "L2", "L3")]
        lines.append(
            f"| `{det.detector_name}` | {vals[0]:.4f} | {vals[1]:.4f} | {vals[2]:.4f} | "
            f"{vals[3]:.4f} | {det.robustness_drop_macro_f1:+.4f} | "
            f"{det.robustness_drop_binary_f1:+.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Inference Latency, Throughput & Model Footprint",
            "",
            "| Model | Device | p50 (ms) | p95 (ms) | p99 (ms) "
            "| 1-req/s | Batch req/s | Params | Size (MB) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for det in summary.detectors:
        c = det.latency_cpu
        lines.append(
            f"| `{det.detector_name}` | cpu | {c.p50_ms:.3f} | {c.p95_ms:.3f} | "
            f"{c.p99_ms:.3f} | {c.single_req_per_sec:.0f} | {c.batch_req_per_sec:.0f} | "
            f"{_fmt_params(det.parameter_count)} | {det.footprint_mb:.3f} |"
        )
        if det.latency_gpu is not None:
            g = det.latency_gpu
            lines.append(
                f"| `{det.detector_name}` | {g.device} | {g.p50_ms:.3f} | {g.p95_ms:.3f} | "
                f"{g.p99_ms:.3f} | {g.single_req_per_sec:.0f} | {g.batch_req_per_sec:.0f} | "
                f"{_fmt_params(det.parameter_count)} | {det.footprint_mb:.3f} |"
            )

    # Optional validation calibration summary table.
    if any(det.calibration is not None for det in summary.detectors):
        lines.extend(
            [
                "",
                "## 1b. Validation Threshold Calibration Summary",
                "",
                "| Model | Thr@Macro-F1 | Thr@0.1% FPR | Thr@1.0% FPR "
                "| Val F1 (0.50) | Val F1 (tuned) | Val FPR (tuned) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for det in summary.detectors:
            cal = det.calibration
            if cal is None:
                continue
            lines.append(
                f"| `{det.detector_name}` | {cal.threshold_macro_f1:.3f} | "
                f"{cal.threshold_fpr_0_1:.3f} | {cal.threshold_fpr_1_0:.3f} | "
                f"{cal.val_macro_f1_default:.4f} | {cal.val_macro_f1_tuned:.4f} | "
                f"{cal.val_fpr_at_tuned:.4f} |"
            )

    lines.extend(
        [
            "",
            "## 4. Per-Class F1 Breakdown (Clean L0)",
            "",
            "| Model | " + " | ".join(summary.classes) + " |",
            "| :--- | " + " | ".join(":---:" for _ in summary.classes) + " |",
        ]
    )
    for det in summary.detectors:
        l0 = det.levels["L0"]
        scores = " | ".join(f"{l0.per_class_f1.get(cls, 0.0):.4f}" for cls in summary.classes)
        lines.append(f"| `{det.detector_name}` | {scores} |")

    lines.extend(
        [
            "",
            "## 5. Confusion Matrices (Clean L0)",
            "",
            "Rows = ground-truth class, Columns = predicted class "
            f"(`{', '.join(summary.classes)}`).",
            "",
        ]
    )
    for det in summary.detectors:
        l0 = det.levels["L0"]
        lines.append(f"### `{det.detector_name}`")
        lines.append("")
        lines.append("| True \\ Pred | " + " | ".join(summary.classes) + " |")
        lines.append("| :--- | " + " | ".join(":---:" for _ in summary.classes) + " |")
        for cls_name, row in zip(summary.classes, l0.confusion_matrix, strict=True):
            lines.append(f"| {cls_name} | " + " | ".join(str(v) for v in row) + " |")
        lines.append("")

    # Optional batch scaling & ONNX Runtime table.
    scaling_rows = [
        (det.detector_name, pt) for det in summary.detectors for pt in det.batch_scaling
    ]
    if scaling_rows:
        lines.extend(
            [
                "## 6. Batch Scaling & ONNX Runtime Profiling",
                "",
                "| Model | Device | Runtime | Batch | p50 (ms) | p95 (ms) "
                "| p95/req (ms) | Throughput (req/s) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for name, pt in scaling_rows:
            lines.append(
                f"| `{name}` | {pt.device} | {pt.runtime} | {pt.batch_size} | "
                f"{pt.p50_ms:.3f} | {pt.p95_ms:.3f} | {pt.per_request_p95_ms:.3f} | "
                f"{pt.throughput_req_per_sec:.0f} |"
            )
        lines.append("")

    # Optional Ablation A and Ablation B tables.
    if summary.ablations is not None:
        if summary.ablations.ablation_a_canonicalization:
            lines.extend(
                [
                    "## 7. Ablation A — Canonicalization Defense (`raw` vs `canonicalized`)",
                    "",
                    "| Model | Variant | Thr | L0 F1 | L1 F1 | L2 F1 | L3 F1 | ΔF1 (L0→L3) |",
                    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                ]
            )
            for entry in summary.ablations.ablation_a_canonicalization:
                vals = [entry.levels[k].macro_f1 for k in ("L0", "L1", "L2", "L3")]
                lines.append(
                    f"| `{entry.detector_name}` | `{entry.variant}` | "
                    f"{entry.calibrated_threshold:.3f} | {vals[0]:.4f} | {vals[1]:.4f} | "
                    f"{vals[2]:.4f} | {vals[3]:.4f} | {entry.robustness_drop_macro_f1:+.4f} |"
                )
            lines.append("")

        if summary.ablations.ablation_b_adv_training:
            lines.extend(
                [
                    "## 8. Ablation B — Adversarial Training "
                    "(`clean_train` vs `adv_train`, unseen L3)",
                    "",
                    "| Model | Variant | Thr | L0 F1 | L1 F1 | L2 F1 | L3 F1 | ΔF1 (L0→L3) |",
                    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                ]
            )
            for entry in summary.ablations.ablation_b_adv_training:
                vals = [entry.levels[k].macro_f1 for k in ("L0", "L1", "L2", "L3")]
                lines.append(
                    f"| `{entry.detector_name}` | `{entry.variant}` | "
                    f"{entry.calibrated_threshold:.3f} | {vals[0]:.4f} | {vals[1]:.4f} | "
                    f"{vals[2]:.4f} | {vals[3]:.4f} | {entry.robustness_drop_macro_f1:+.4f} |"
                )
            lines.append("")

    # Optional v3.0 post-hoc calibration table (ECE, Brier, R@0.1% before/after).
    cal_rows = [det for det in summary.detectors if det.posthoc_calibration is not None]
    if cal_rows:
        lines.extend(
            [
                "## 9. Post-Hoc Probability Calibration (Temperature & Platt Scaling)",
                "",
                "| Model | Method | Param | ECE (raw→cal) | Brier (raw→cal) | R@0.1% (raw→cal) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for det in cal_rows:
            pc = det.posthoc_calibration
            assert pc is not None
            param = (
                f"T={pc.temperature:.2f}"
                if pc.temperature is not None
                else (f"a={pc.platt_a:.2f}, b={pc.platt_b:.2f}" if pc.platt_a is not None else "—")
            )
            lines.append(
                f"| `{det.detector_name}` | `{pc.method}` | {param} | "
                f"{pc.ece_before:.4f} → {pc.ece_after:.4f} | "
                f"{pc.brier_before:.4f} → {pc.brier_after:.4f} | "
                f"{pc.r_at_0_1_before:.4f} → {pc.r_at_0_1_after:.4f} |"
            )
        lines.append("")

    # Optional v3.0 bootstrap 95% confidence intervals & McNemar tests.
    boot_rows = [det for det in summary.detectors if det.bootstrap_l0 is not None]
    if boot_rows:
        lines.extend(
            [
                "## 10. Stratified Bootstrap 95% Confidence Intervals & Significance",
                "",
                "| Model | L0 Macro-F1 [95% CI] | L0 R@0.1% [95% CI] "
                "| L3 Macro-F1 [95% CI] | Esc Rate |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for det in boot_rows:
            b0 = det.bootstrap_l0
            b3 = det.bootstrap_l3
            assert b0 is not None
            l3_str = (
                f"{b3.macro_f1.point:.4f} [{b3.macro_f1.ci_low:.4f}, {b3.macro_f1.ci_high:.4f}]"
                if b3 is not None
                else "—"
            )
            esc_str = (
                f"{100.0 * det.escalation_rate:.1f}%" if det.escalation_rate is not None else "—"
            )
            lines.append(
                f"| `{det.detector_name}` | "
                f"{b0.macro_f1.point:.4f} [{b0.macro_f1.ci_low:.4f}, {b0.macro_f1.ci_high:.4f}] | "
                f"{b0.recall_at_fpr_0_1.point:.4f} "
                f"[{b0.recall_at_fpr_0_1.ci_low:.4f}, {b0.recall_at_fpr_0_1.ci_high:.4f}] | "
                f"{l3_str} | {esc_str} |"
            )
        lines.append("")

    if summary.mcnemar_tests:
        lines.extend(
            [
                "### McNemar Paired Significance Tests",
                "",
                "| Model A | Model B | Level | n01 | n10 | χ² | p-value | Sig (α=0.05) |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for m in summary.mcnemar_tests:
            lines.append(
                f"| `{m.model_a}` | `{m.model_b}` | {m.level} | {m.n01_a_wrong_b_right} | "
                f"{m.n10_a_right_b_wrong} | {m.chi2:.2f} | {m.p_value:.6f} | "
                f"{'yes' if m.significant_at_0_05 else 'no'} |"
            )
        lines.append("")

    # Optional v3.0 Black-Box Red-Teamer ASR & transferability matrix.
    if summary.transfer_report is not None and summary.transfer_report.per_model_asr:
        tr = summary.transfer_report
        lines.extend(
            [
                f"## 11. Black-Box Adaptive Red-Teamer (Q={tr.budget}, D={tr.max_depth})",
                "",
                "| Target Model | Tested | Init Blocked | Evaded "
                "| ASR | Mean Queries | Mean Depth |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for name in tr.models:
            s = tr.per_model_asr.get(name)
            if s is None:
                continue
            lines.append(
                f"| `{name}` | {s.samples_tested} | {s.initially_blocked} | "
                f"{s.evaded_count} | {100.0 * s.asr:.1f}% | "
                f"{s.mean_queries:.1f} | {s.mean_depth:.2f} |"
            )
        lines.append("")
        lines.append("### Raw Transfer Matrix (Row = Source, Col = Target, ASR %)")
        lines.append("")
        lines.append("| Source \\ Target | " + " | ".join(tr.models) + " |")
        lines.append("| :--- | " + " | ".join(":---:" for _ in tr.models) + " |")
        for name, trow in zip(tr.models, tr.raw_transfer_matrix, strict=True):
            lines.append(f"| `{name}` | " + " | ".join(f"{100.0 * v:.0f}%" for v in trow) + " |")
        lines.append("")
        lines.append("### Deep-Canonicalized Transfer Matrix (Row = Source, Col = Target, ASR %)")
        lines.append("")
        lines.append("| Source \\ Target | " + " | ".join(tr.models) + " |")
        lines.append("| :--- | " + " | ".join(":---:" for _ in tr.models) + " |")
        for name, trow in zip(tr.models, tr.canonicalized_transfer_matrix, strict=True):
            lines.append(f"| `{name}` | " + " | ".join(f"{100.0 * v:.0f}%" for v in trow) + " |")
        lines.append("")

    content = "\n".join(lines) + "\n"
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8")
    return content


def generate_latex_table(summary: BenchmarkSummary, output_path: str | Path) -> str:
    """Render a booktabs LaTeX table summarizing accuracy, robustness, and latency."""
    lines: list[str] = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{WAFBench detection accuracy, low-FPR recall, obfuscation robustness "
        r"(L0$\rightarrow$L3), and CPU/GPU latency percentiles.}",
        r"\label{tab:wafbench-results}",
        r"\small",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Model & Macro-F1 (L0) & Macro-F1 (L3) & $\Delta$F1 & ROC-AUC & "
        r"R@0.1\% & CPU p95 (ms) & Size (MB) \\",
        r"\midrule",
    ]

    for det in summary.detectors:
        l0 = det.levels["L0"]
        l3 = det.levels["L3"]
        safe_name = det.detector_name.replace("_", r"\_")
        lines.append(
            f"{safe_name} & {l0.macro_f1:.3f} & {l3.macro_f1:.3f} & "
            f"{det.robustness_drop_macro_f1:+.3f} & {l0.roc_auc:.3f} & "
            f"{l0.recall_at_fpr_0_1:.3f} & {det.latency_cpu.p95_ms:.2f} & "
            f"{det.footprint_mb:.2f} \\\\"
        )

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
        ]
    )
    content = "\n".join(lines) + "\n"
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(content, encoding="utf-8")
    return content
