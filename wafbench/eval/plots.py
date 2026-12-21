"""Publication-quality matplotlib visualizers for WAFBench evaluations."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from wafbench.types import AblationReport, DetectorEvalResult, TransferMatrixReport

# Colorblind-safe Okabe-Ito palette.
_PALETTE = (
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # bluish green
    "#D55E00",  # vermillion
    "#CC79A7",  # reddish purple
    "#56B4E9",  # sky blue
    "#000000",  # black
)
_MARKERS = ("o", "s", "^", "D", "v", "P")


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.9,
            "legend.fontsize": 8.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def plot_roc_curves(results: Sequence[DetectorEvalResult], output_path: str | Path) -> Path:
    """Save 2-panel ROC figure (full ROC + zoomed low-FPR [0, 0.05] panel)."""
    _apply_style()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)

    for idx, res in enumerate(results):
        l0 = res.levels.get("L0")
        if l0 is None or not l0.fpr_curve:
            continue
        color = _PALETTE[idx % len(_PALETTE)]
        label = f"{res.detector_name} (AUC={l0.roc_auc:.3f})"
        ax_full.plot(l0.fpr_curve, l0.tpr_curve, color=color, lw=2.0, label=label)
        ax_zoom.plot(l0.fpr_curve, l0.tpr_curve, color=color, lw=2.0, label=res.detector_name)

    ax_full.plot([0, 1], [0, 1], color="#888888", ls=":", lw=1.2, label="Random")
    ax_full.set_xlim(-0.01, 1.01)
    ax_full.set_xlabel("False Positive Rate (FPR)")
    ax_full.set_ylim(-0.01, 1.03)
    ax_full.set_ylabel("True Positive Rate (Recall)")
    ax_full.set_title("ROC Curves — Clean Requests (L0)")
    ax_full.legend(loc="lower right")

    ax_zoom.axvline(0.001, color="#D55E00", ls="--", lw=1.2, alpha=0.85, label="FPR = 0.1%")
    ax_zoom.axvline(0.01, color="#56B4E9", ls="--", lw=1.2, alpha=0.85, label="FPR = 1.0%")
    ax_zoom.set_xlim(-0.001, 0.05)
    ax_zoom.set_ylim(-0.02, 1.03)
    ax_zoom.set_xlabel("False Positive Rate (FPR)")
    ax_zoom.set_ylabel("True Positive Rate (Recall)")
    ax_zoom.set_title("Low-FPR Operating Regime (0% – 5%)")
    ax_zoom.legend(loc="lower right", fontsize=8)

    fig.tight_layout(pad=1.6)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_obfuscation_degradation(
    results: Sequence[DetectorEvalResult],
    output_path: str | Path,
) -> Path:
    """Save 2-panel F1 degradation chart across obfuscation levels L0 -> L3."""
    _apply_style()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    level_keys = ("L0", "L1", "L2", "L3")
    x = np.arange(len(level_keys))

    fig, (ax_macro, ax_bin) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)

    for idx, res in enumerate(results):
        color = _PALETTE[idx % len(_PALETTE)]
        marker = _MARKERS[idx % len(_MARKERS)]
        macro_vals = [res.levels[k].macro_f1 if k in res.levels else np.nan for k in level_keys]
        bin_vals = [res.levels[k].f1 if k in res.levels else np.nan for k in level_keys]
        drop_macro = res.robustness_drop_macro_f1
        drop_bin = res.robustness_drop_binary_f1

        ax_macro.plot(
            x,
            macro_vals,
            color=color,
            marker=marker,
            markersize=6.5,
            lw=2.0,
            label=f"{res.detector_name} (Δ={drop_macro:+.3f})",
        )
        ax_bin.plot(
            x,
            bin_vals,
            color=color,
            marker=marker,
            markersize=6.5,
            lw=2.0,
            label=f"{res.detector_name} (Δ={drop_bin:+.3f})",
        )

    for ax, title, ylabel in (
        (ax_macro, "Multi-Class Macro-F1 Under Evasion", "Macro-F1"),
        (ax_bin, "Binary Attack Detection F1 Under Evasion", "Binary F1"),
    ):
        ax.set_xticks(x)
        ax.set_xticklabels(["L0\n(Clean)", "L1\n(Mild)", "L2\n(Moderate)", "L3\n(Heavy)"])
        ax.set_ylim(0.0, 1.06)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="lower left", fontsize=8)

    fig.tight_layout(pad=1.6)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_latency_vs_f1(results: Sequence[DetectorEvalResult], output_path: str | Path) -> Path:
    """Save latency (p95 ms, log scale) vs. Macro-F1 scatter plot for L0 and L3."""
    _apply_style()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_l0, ax_l3) = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=300, sharey=True)

    for ax, level_key, title in (
        (ax_l0, "L0", "Clean Traffic (L0): p95 Latency vs Macro-F1"),
        (ax_l3, "L3", "Heavy Obfuscation (L3): p95 Latency vs Macro-F1"),
    ):
        ax.axvspan(0.01, 5.0, color="#009E73", alpha=0.08, label="Inline WAF budget (≤5 ms)")
        ax.axvline(5.0, color="#009E73", ls="--", lw=1.2, alpha=0.7)

        points: list[tuple[float, float, str, str, str, float]] = []
        for idx, res in enumerate(results):
            lvl = res.levels.get(level_key)
            if lvl is None:
                continue
            color = _PALETTE[idx % len(_PALETTE)]
            size = 95.0 + min(res.footprint_mb, 20.0) * 32.0

            cpu_lat = max(res.latency_cpu.p95_ms, 0.02)
            ax.scatter(
                cpu_lat,
                lvl.macro_f1,
                s=size,
                color=color,
                marker="o",
                edgecolors="white",
                linewidths=1.0,
                zorder=4,
                label=f"{res.detector_name} (CPU)" if level_key == "L0" else None,
            )
            points.append(
                (
                    cpu_lat,
                    lvl.macro_f1,
                    f"{res.detector_name} ({res.latency_cpu.p95_ms:.2f}ms)",
                    color,
                    "cpu",
                    size,
                )
            )

            if res.latency_gpu is not None:
                gpu_lat = max(res.latency_gpu.p95_ms, 0.02)
                ax.scatter(
                    gpu_lat,
                    lvl.macro_f1,
                    s=size,
                    color=color,
                    marker="^",
                    edgecolors="black",
                    linewidths=0.8,
                    zorder=5,
                    label=f"{res.detector_name} (GPU)" if level_key == "L0" else None,
                )
                points.append(
                    (
                        gpu_lat,
                        lvl.macro_f1,
                        f"{res.detector_name} [GPU] ({res.latency_gpu.p95_ms:.2f}ms)",
                        color,
                        "gpu",
                        size,
                    )
                )

        # Place non-overlapping labels by sorting descending in y and enforcing min dy gap.
        points_sorted = sorted(points, key=lambda item: (item[1], -item[0]), reverse=True)
        # Keep clustered mid-right points cleanly separated vertically.
        placed_left: list[float] = []
        placed_right: list[float] = []
        min_gap = 0.075
        for px, py, text, color, _kind, _size in points_sorted:
            if px < 0.8:
                ty = py - 0.055
                ax.annotate(
                    text,
                    xy=(px, py),
                    xytext=(px * 1.15, ty),
                    fontsize=7.3,
                    color=color,
                    ha="left",
                    va="top",
                )
                continue

            use_right = px >= 3.6
            placed = placed_right if use_right else placed_left
            ty = py
            for prev_y in placed:
                if abs(ty - prev_y) < min_gap:
                    ty = prev_y - min_gap
            ty = max(0.06, min(1.03, ty))
            placed.append(ty)

            if use_right:
                tx = 8.5 if px < 7.0 else px * 1.48
                ha = "left"
            else:
                tx = px * 0.58 if px > 1.8 else px * 0.72
                ha = "right"
            tx = min(tx, 92.0)

            ax.annotate(
                text,
                xy=(px, py),
                xytext=(tx, ty),
                fontsize=7.0,
                color=color,
                ha=ha,
                va="center",
                arrowprops={"arrowstyle": "-", "color": color, "alpha": 0.45, "lw": 0.8},
            )

        ax.set_xscale("log")
        ax.set_xlim(0.02, 220.0)
        ax.set_ylim(-0.02, 1.09)
        ax.set_xlabel("Single-Request p95 Latency (ms, log scale)")
        ax.set_title(title)

    ax_l0.set_ylabel("Multi-Class Macro-F1")
    ax_l0.legend(loc="lower left", fontsize=7.0, ncol=1)

    fig.suptitle(
        "Marker size scales with model footprint (MB)  |  ● CPU   ▲ CUDA GPU",
        y=0.99,
        fontsize=9.5,
        color="#444444",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95), pad=1.4)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_batch_scaling(
    results: Sequence[DetectorEvalResult],
    output_path: str | Path,
) -> Path:
    """Save 2-panel batch scaling figure: throughput and amortized p95 latency."""
    _apply_style()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_tput, ax_lat) = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=300)
    series_specs: list[tuple[str, str, str, str, str]] = [
        ("char_cnn", "cpu", "pytorch", "#0072B2", "o-"),
        ("char_cnn", "cpu", "onnxruntime", "#0072B2", "s--"),
        ("char_cnn", "cuda", "pytorch", "#0072B2", "^:"),
        ("tiny_transformer", "cpu", "pytorch", "#D55E00", "o-"),
        ("tiny_transformer", "cpu", "onnxruntime", "#D55E00", "s--"),
        ("tiny_transformer", "cuda", "pytorch", "#D55E00", "^:"),
        ("tfidf_lgbm", "cpu", "cpu", "#009E73", "D-"),
    ]
    pretty_rt = {
        ("cpu", "pytorch"): "CPU (PyTorch)",
        ("cpu", "onnxruntime"): "CPU (ONNX RT)",
        ("cuda", "pytorch"): "CUDA (RTX 3050)",
        ("cpu", "cpu"): "CPU (LightGBM)",
    }

    by_name = {res.detector_name: res for res in results}
    plotted = 0
    for name, device, runtime, color, style in series_specs:
        res = by_name.get(name)
        if res is None or not res.batch_scaling:
            continue
        pts = [p for p in res.batch_scaling if p.device == device and p.runtime == runtime]
        if not pts:
            continue
        pts.sort(key=lambda p: p.batch_size)
        xs = [p.batch_size for p in pts]
        tputs = [p.throughput_req_per_sec for p in pts]
        lats = [p.per_request_p95_ms for p in pts]
        label = f"{name} · {pretty_rt.get((device, runtime), f'{device}/{runtime}')}"
        marker, ls = style[0], style[1:]
        ax_tput.plot(xs, tputs, color=color, marker=marker, ls=ls, lw=2.0, ms=6.0, label=label)
        ax_lat.plot(xs, lats, color=color, marker=marker, ls=ls, lw=2.0, ms=6.0, label=label)
        plotted += 1

    if plotted == 0:
        ax_tput.text(0.5, 0.5, "No batch scaling data", ha="center", va="center")
        ax_lat.text(0.5, 0.5, "No batch scaling data", ha="center", va="center")

    ticks = [1, 8, 32, 64]
    for ax in (ax_tput, ax_lat):
        ax.set_xscale("log", base=2)
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.set_xlabel("Batch Size (requests)")

    ax_tput.set_yscale("log")
    ax_tput.set_ylabel("Throughput (req/s, log scale)")
    ax_tput.set_title("Batch Throughput Scaling: CPU vs ONNX RT vs CUDA")
    ax_tput.legend(loc="upper left", fontsize=7.4)

    ax_lat.set_yscale("log")
    ax_lat.axhspan(0.01, 5.0, color="#009E73", alpha=0.08, label="Inline WAF budget (≤5 ms)")
    ax_lat.axhline(5.0, color="#009E73", ls="--", lw=1.1, alpha=0.75)
    ax_lat.set_ylabel("Amortized p95 Latency / Req (ms, log scale)")
    ax_lat.set_title("Per-Request p95 Latency vs Batch Size")
    ax_lat.legend(loc="lower left", fontsize=7.2)

    fig.tight_layout(pad=1.5)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_ablation_robustness(
    ablations: AblationReport,
    output_path: str | Path,
) -> Path:
    """Save 2-panel grouped bar chart for Ablation A and Ablation B at L3."""
    _apply_style()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=300, sharey=True)

    def _draw_panel(
        ax: plt.Axes,
        entries: Sequence[object],
        base_variant: str,
        improved_variant: str,
        base_label: str,
        improved_label: str,
        title: str,
    ) -> None:
        from wafbench.types import AblationEntry

        typed: list[AblationEntry] = [e for e in entries if isinstance(e, AblationEntry)]
        names: list[str] = []
        for entry in typed:
            if entry.detector_name not in names:
                names.append(entry.detector_name)
        if not names:
            ax.text(0.5, 0.5, "No ablation data", ha="center", va="center")
            ax.set_title(title)
            return

        lookup = {(e.detector_name, e.variant): e for e in typed}
        x = np.arange(len(names))
        width = 0.34
        base_l3 = [
            lookup[(n, base_variant)].levels["L3"].macro_f1 if (n, base_variant) in lookup else 0.0
            for n in names
        ]
        imp_l3 = [
            lookup[(n, improved_variant)].levels["L3"].macro_f1
            if (n, improved_variant) in lookup
            else 0.0
            for n in names
        ]
        base_l0 = [
            lookup[(n, base_variant)].levels["L0"].macro_f1 if (n, base_variant) in lookup else 0.0
            for n in names
        ]
        imp_l0 = [
            lookup[(n, improved_variant)].levels["L0"].macro_f1
            if (n, improved_variant) in lookup
            else 0.0
            for n in names
        ]

        bars1 = ax.bar(x - width / 2, base_l3, width, color="#7A8B99", label=f"{base_label} (L3)")
        bars2 = ax.bar(
            x + width / 2, imp_l3, width, color="#009E73", label=f"{improved_label} (L3)"
        )
        # Show L0 Macro-F1 reference markers above each bar.
        ax.scatter(
            x - width / 2,
            base_l0,
            color="#333333",
            marker="_",
            s=180,
            linewidths=2.0,
            zorder=5,
            label="L0 Macro-F1 ref",
        )
        ax.scatter(
            x + width / 2,
            imp_l0,
            color="#333333",
            marker="_",
            s=180,
            linewidths=2.0,
            zorder=5,
        )

        for i, (b1, b2) in enumerate(zip(bars1, bars2, strict=True)):
            v1, v2 = b1.get_height(), b2.get_height()
            delta = v2 - v1
            ax.text(
                b1.get_x() + b1.get_width() / 2,
                v1 + 0.015,
                f"{v1:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                color="#333333",
            )
            ax.text(
                b2.get_x() + b2.get_width() / 2,
                v2 + 0.015,
                f"{v2:.2f}\n({delta:+.2f})",
                ha="center",
                va="bottom",
                fontsize=7.4,
                fontweight="bold",
                color="#00664B" if delta >= 0 else "#B03000",
            )
            _ = i

        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_ylim(0.0, 1.12)
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=7.5)

    _draw_panel(
        ax_a,
        ablations.ablation_a_canonicalization,
        "raw",
        "canonicalized",
        "Raw Parser",
        "Deep Canonicalized",
        "Ablation A: Canonicalization Defense (L3 Macro-F1)",
    )
    _draw_panel(
        ax_b,
        ablations.ablation_b_adv_training,
        "clean_train",
        "adv_train",
        "Clean Train",
        "Adv Train (L0–L2)",
        "Ablation B: Adversarial Training on Unseen L3",
    )
    ax_a.set_ylabel("Multi-Class Macro-F1")

    fig.tight_layout(pad=1.5)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_reliability_diagrams(
    results: Sequence[DetectorEvalResult],
    output_path: str | Path,
) -> Path:
    """Save grid of reliability diagrams comparing raw vs post-hoc calibrated risk."""
    _apply_style()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with_cal = [r for r in results if r.posthoc_calibration is not None]
    if not with_cal:
        fig, ax = plt.subplots(figsize=(6, 4), dpi=300)
        ax.text(0.5, 0.5, "No post-hoc calibration data", ha="center", va="center")
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
        return out

    n = len(with_cal)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.3 * cols, 3.8 * rows), dpi=300, squeeze=False)

    for idx, res in enumerate(with_cal):
        ax = axes[idx // cols][idx % cols]
        rep = res.posthoc_calibration
        assert rep is not None
        ax.plot([0, 1], [0, 1], color="#666666", ls=":", lw=1.2, label="Perfect")

        cb = rep.curve_before
        ca = rep.curve_after
        bx = [c for c, cnt in zip(cb.bin_confidences, cb.bin_counts, strict=True) if cnt > 0]
        by = [a for a, cnt in zip(cb.bin_accuracies, cb.bin_counts, strict=True) if cnt > 0]
        ax_x = [c for c, cnt in zip(ca.bin_confidences, ca.bin_counts, strict=True) if cnt > 0]
        ax_y = [a for a, cnt in zip(ca.bin_accuracies, ca.bin_counts, strict=True) if cnt > 0]

        if bx:
            ax.plot(
                bx,
                by,
                "o--",
                color="#D55E00",
                lw=1.7,
                ms=5.0,
                label=f"Raw (ECE={rep.ece_before:.3f})",
            )
        if ax_x:
            ax.plot(
                ax_x,
                ax_y,
                "s-",
                color="#0072B2",
                lw=2.0,
                ms=5.0,
                label=f"Cal (ECE={rep.ece_after:.3f})",
            )

        param_str = (
            f"T={rep.temperature:.2f}"
            if rep.temperature is not None
            else (
                f"a={rep.platt_a:.2f}, b={rep.platt_b:.2f}"
                if rep.platt_a is not None
                else rep.method
            )
        )
        ax.set_title(f"{res.detector_name} ({param_str})", fontsize=10)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("Predicted Risk")
        ax.set_ylabel("Empirical Attack Rate")
        ax.text(
            0.03,
            0.84,
            f"Brier: {rep.brier_before:.3f} → {rep.brier_after:.3f}",
            fontsize=7.3,
            color="#333333",
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "alpha": 0.85,
                "edgecolor": "#dddddd",
            },
        )
        ax.legend(loc="lower right", fontsize=7.2)

    for idx in range(n, rows * cols):
        axes[idx // cols][idx % cols].set_visible(False)

    fig.suptitle(
        "Post-Hoc Probability Calibration — Reliability Diagrams (L0)",
        y=1.01,
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout(pad=1.4)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_cascade_pareto(
    results: Sequence[DetectorEvalResult],
    output_path: str | Path,
) -> Path:
    """Save L0 and L3 CPU p95 latency vs Macro-F1 Pareto frontier with Cascade highlight."""
    _apply_style()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_l0, ax_l3) = plt.subplots(1, 2, figsize=(12.2, 5.1), dpi=300, sharey=True)
    for ax, lvl_key, title in (
        (ax_l0, "L0", "Clean Traffic (L0): CPU p95 Latency vs Macro-F1"),
        (ax_l3, "L3", "Heavy Obfuscation (L3): CPU p95 Latency vs Macro-F1"),
    ):
        ax.axvspan(0.01, 5.0, color="#009E73", alpha=0.08, label="Inline WAF budget (≤5 ms)")
        ax.axvline(5.0, color="#009E73", ls="--", lw=1.1, alpha=0.75)

        pts: list[tuple[float, float, str, str, bool]] = []
        for idx, res in enumerate(results):
            lvl = res.levels.get(lvl_key)
            if lvl is None:
                continue
            x_val = max(res.latency_cpu.p95_ms, 0.02)
            y_val = lvl.macro_f1
            is_cascade = res.model_type == "cascade"
            color = "#E69F00" if is_cascade else _PALETTE[idx % len(_PALETTE)]
            if is_cascade:
                esc_pct = 100.0 * (res.escalation_rate or 0.0)
                ax.scatter(
                    x_val,
                    y_val,
                    s=320,
                    color="#FFD166",
                    marker="*",
                    edgecolors="#B06000",
                    linewidths=1.2,
                    zorder=6,
                    label=f"{res.detector_name} (esc={esc_pct:.1f}%)",
                )
                lbl = f"{res.detector_name}\n({res.latency_cpu.p95_ms:.2f}ms, esc={esc_pct:.1f}%)"
            else:
                ax.scatter(
                    x_val,
                    y_val,
                    s=120,
                    color=color,
                    marker="o",
                    edgecolors="white",
                    linewidths=0.9,
                    zorder=4,
                    label=res.detector_name if lvl_key == "L0" else None,
                )
                lbl = f"{res.detector_name} ({res.latency_cpu.p95_ms:.2f}ms)"
            pts.append((x_val, y_val, lbl, "#8A4B00" if is_cascade else color, is_cascade))

        pts_by_x = sorted(pts, key=lambda p: p[0])
        frontier_x: list[float] = []
        frontier_y: list[float] = []
        best_y = -1.0
        for px, py, _lbl, _c, _is_c in pts_by_x:
            if py > best_y:
                best_y = py
                frontier_x.append(px)
                frontier_y.append(py)
        if len(frontier_x) >= 2:
            ax.plot(
                frontier_x,
                frontier_y,
                "--",
                color="#444444",
                lw=1.4,
                alpha=0.65,
                label="Pareto frontier",
            )

        placed_l: list[float] = []
        placed_r: list[float] = []
        for px, py, lbl, color, is_c in sorted(pts, key=lambda p: p[1], reverse=True):
            use_r = is_c or px >= 4.0
            placed = placed_r if use_r else placed_l
            gap = 0.11 if is_c else 0.08
            ty = py
            for prev_y in placed:
                if abs(ty - prev_y) < gap:
                    ty = prev_y - gap
            ty = max(0.08, min(1.02, ty))
            placed.append(ty)
            if px < 0.3:
                tx = px * 1.18
                ha = "left"
                ty = max(0.08, py - 0.09)
            elif use_r:
                tx = px * 1.45 if px >= 2.0 else 7.5
                tx = min(tx, 95.0)
                ha = "left"
            else:
                tx = max(0.04, px * 0.48)
                ha = "right"
            ax.annotate(
                lbl,
                xy=(px, py),
                xytext=(tx, ty),
                fontsize=7.3 if is_c else 6.9,
                fontweight="bold" if is_c else "normal",
                color=color,
                ha=ha,
                va="center",
                arrowprops={"arrowstyle": "-", "color": color, "alpha": 0.45, "lw": 0.8},
            )

        ax.set_xscale("log")
        ax.set_xlim(0.02, 240.0)
        ax.set_ylim(-0.02, 1.09)
        ax.set_xlabel("CPU Single-Request p95 Latency (ms, log scale)")
        ax.set_title(title)

    ax_l0.set_ylabel("Multi-Class Macro-F1")
    ax_l0.legend(loc="lower left", fontsize=7.0)
    ax_l3.legend(loc="upper right", fontsize=7.0)

    fig.tight_layout(pad=1.5)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_evasion_transfer_matrix(
    transfer_report: TransferMatrixReport,
    output_path: str | Path,
) -> Path:
    """Save 2-panel annotated heatmap of raw vs canonicalized adversarial transfer ASR."""
    _apply_style()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    models = transfer_report.models
    raw_mat = np.asarray(transfer_report.raw_transfer_matrix, dtype=np.float64) * 100.0
    canon_mat = np.asarray(transfer_report.canonicalized_transfer_matrix, dtype=np.float64) * 100.0

    fig, (ax_raw, ax_can) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)
    im = None
    for ax, mat, title in (
        (ax_raw, raw_mat, "Raw Parser Transfer ASR (%)"),
        (ax_can, canon_mat, "Deep-Canonicalized Transfer ASR (%)"),
    ):
        im = ax.imshow(mat, vmin=0.0, vmax=100.0, cmap="YlOrRd", aspect="auto")
        ax.set_xticks(np.arange(len(models)))
        ax.set_yticks(np.arange(len(models)))
        ax.set_xticklabels(models, rotation=28, ha="right", fontsize=8.5)
        ax.set_yticklabels(models, fontsize=8.5)
        ax.set_xlabel("Target Detector")
        ax.set_ylabel("Source Detector (Evader Crafted Against)")
        ax.set_title(title)
        ax.grid(False)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt_color = "white" if val >= 55.0 else "#1a1a1a"
                ax.text(
                    j,
                    i,
                    f"{val:.0f}%",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=8.8,
                    fontweight="bold",
                )

    fig.subplots_adjust(left=0.10, right=0.87, wspace=0.42, bottom=0.22, top=0.86)
    if im is not None:
        cax = fig.add_axes((0.895, 0.22, 0.018, 0.64))
        fig.colorbar(im, cax=cax, label="Transfer Evasion Rate (%)")

    fig.suptitle(
        f"Black-Box Adaptive Evasion Transferability "
        f"(Q={transfer_report.budget}, D={transfer_report.max_depth})",
        y=0.98,
        fontsize=11.5,
        fontweight="bold",
    )
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def generate_all_plots(
    results: Sequence[DetectorEvalResult],
    figures_dir: str | Path,
    *,
    ablations: AblationReport | None = None,
    transfer_report: TransferMatrixReport | None = None,
    docs_figures_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Generate all standard benchmark figures and return their paths."""
    out_dir = Path(figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {
        "roc_curves": plot_roc_curves(results, out_dir / "roc_curves.png"),
        "obfuscation_degradation": plot_obfuscation_degradation(
            results,
            out_dir / "obfuscation_degradation.png",
        ),
        "latency_vs_f1": plot_latency_vs_f1(results, out_dir / "latency_vs_f1.png"),
    }
    if any(r.batch_scaling for r in results):
        bs_path = plot_batch_scaling(results, out_dir / "batch_scaling.png")
        paths["batch_scaling"] = bs_path
        if docs_figures_dir is not None:
            docs_dir = Path(docs_figures_dir)
            docs_dir.mkdir(parents=True, exist_ok=True)
            paths["batch_scaling_docs"] = plot_batch_scaling(
                results, docs_dir / "batch_scaling.png"
            )
    if ablations is not None and (
        ablations.ablation_a_canonicalization or ablations.ablation_b_adv_training
    ):
        paths["ablation_robustness"] = plot_ablation_robustness(
            ablations,
            out_dir / "ablation_robustness.png",
        )
    if any(r.posthoc_calibration is not None for r in results):
        paths["reliability_diagrams"] = plot_reliability_diagrams(
            results,
            out_dir / "reliability_diagrams.png",
        )
    if any(r.model_type == "cascade" for r in results):
        paths["cascade_pareto"] = plot_cascade_pareto(
            results,
            out_dir / "cascade_pareto.png",
        )
    if transfer_report is not None and transfer_report.models:
        paths["evasion_transfer_matrix"] = plot_evasion_transfer_matrix(
            transfer_report,
            out_dir / "evasion_transfer_matrix.png",
        )
    return paths
