"""Polished Typer + Rich CLI for generating, training, benchmarking, red-teaming, and proxying."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Literal

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from wafbench.data import generate_benchmark_corpus, load_corpus, save_corpus
from wafbench.eval import (
    BenchmarkHarness,
    generate_all_plots,
    generate_latex_table,
    generate_markdown_report,
    plot_evasion_transfer_matrix,
)
from wafbench.models import CascadeDetector, create_detector, load_detector
from wafbench.obfuscation import ObfuscationLevel, ObfuscationPipeline
from wafbench.parsing import HttpRequestParser
from wafbench.redteam import run_transfer_benchmark
from wafbench.serve import create_app, create_proxy_app
from wafbench.types import BenchmarkSummary
from wafbench.utils import load_experiment_config, set_global_seed

app = typer.Typer(
    name="wafbench",
    help="End-to-end web attack detection, adversarial robustness & reverse-proxy WAF benchmark.",
    add_completion=False,
)
console = Console()


def _discover_models(models_dir: Path) -> list[Path]:
    return sorted(
        p
        for p in models_dir.iterdir()
        if p.is_dir() and ((p / "metadata.json").exists() or (p / "config.json").exists())
    )


@app.command()
def generate(
    output_dir: Path = typer.Option(Path("data/corpus"), help="Directory to write JSONL splits."),
    train_size: int = typer.Option(3000, min=20, help="Number of training requests."),
    val_size: int = typer.Option(1000, min=12, help="Number of validation requests."),
    test_size: int = typer.Option(2000, min=20, help="Number of test requests."),
    seed: int = typer.Option(42, help="Deterministic RNG seed."),
) -> None:
    """Generate a stratified, zero-leakage synthetic benchmark corpus."""
    set_global_seed(seed)
    corpus = generate_benchmark_corpus(
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        seed=seed,
    )
    counts = save_corpus(corpus, output_dir)

    table = Table(title="WAFBench Generated Corpus (Zero Template Leakage Verified)")
    table.add_column("Split", style="cyan")
    table.add_column("Total", justify="right")
    table.add_column("Benign", justify="right")
    table.add_column("Attacks", justify="right")
    table.add_column("Unique Templates", justify="right")
    for split, items in corpus.items():
        benign = sum(1 for s in items if s.label == "benign")
        attacks = len(items) - benign
        templates = len({s.template_id for s in items})
        table.add_row(split, str(counts[split]), str(benign), str(attacks), str(templates))
    console.print(table)
    console.print(f"[green]Saved corpus to[/green] {output_dir.resolve()}")


@app.command()
def train(
    config: Path = typer.Option(..., exists=True, help="YAML experiment configuration file."),
    data_dir: Path = typer.Option(Path("data/corpus"), exists=True, help="Corpus directory."),
    output_dir: Path = typer.Option(
        Path("artifacts/models"),
        help="Directory where trained model artifacts are saved.",
    ),
) -> None:
    """Train all detectors declared in a YAML configuration file."""
    cfg = load_experiment_config(config)
    set_global_seed(cfg.seed)
    corpus = load_corpus(data_dir)
    if "train" not in corpus or not corpus["train"]:
        raise typer.BadParameter(f"No train.jsonl samples found in {data_dir}")

    parser = HttpRequestParser(max_length=cfg.max_length, deep_canonicalize=cfg.deep_canonicalize)
    train_samples = corpus["train"]
    val_samples = corpus.get("val", [])
    train_reqs = [parser.parse(s.request) for s in train_samples]
    train_labels = [s.label_id for s in train_samples]
    val_reqs = [parser.parse(s.request) for s in val_samples] if val_samples else None
    val_labels = [s.label_id for s in val_samples] if val_samples else None

    table = Table(title=f"Training Run: {cfg.experiment_name}")
    table.add_column("Model", style="cyan")
    table.add_column("Type")
    table.add_column("Device")
    table.add_column("Params", justify="right")
    table.add_column("Size (MB)", justify="right")
    table.add_column("Time (s)", justify="right")
    table.add_column("Summary")

    output_dir.mkdir(parents=True, exist_ok=True)
    for spec in cfg.models:
        console.print(f"[bold]Training[/bold] `{spec.name}` ({spec.model_type})...")
        t0 = time.perf_counter()
        detector = create_detector(spec.model_type, name=spec.name, **spec.params)
        stats = detector.fit(
            train_reqs,
            train_labels,
            val_requests=val_reqs,
            val_labels=val_labels,
        )
        detector.save(output_dir / spec.name)
        elapsed = time.perf_counter() - t0
        summary_str = ", ".join(f"{k}={v}" for k, v in stats.items() if v is not None)
        table.add_row(
            spec.name,
            spec.model_type,
            detector.device_info(),
            f"{detector.parameter_count():,}",
            f"{detector.footprint_mb():.3f}",
            f"{elapsed:.2f}",
            summary_str,
        )

    console.print(table)
    console.print(f"[green]Saved artifacts to[/green] {output_dir.resolve()}")


@app.command()
def cascade(
    models_dir: Path = typer.Option(
        Path("artifacts/models"),
        exists=True,
        help="Directory containing trained Stage 1 and Stage 2 detectors.",
    ),
    data_dir: Path = typer.Option(Path("data/corpus"), exists=True, help="Corpus directory."),
    output_dir: Path = typer.Option(
        Path("artifacts/models/cascade_waf"),
        help="Output directory for persisted cascade_waf artifact.",
    ),
    stage1: str = typer.Option("tfidf_lgbm", help="Fast Stage 1 detector name."),
    stage2: str = typer.Option("char_cnn", help="Deep Stage 2 detector name."),
    max_escalation: float = typer.Option(
        0.15,
        min=0.01,
        max=0.5,
        help="Max allowed validation escalation rate.",
    ),
    use_onnx: bool = typer.Option(
        True,
        "--onnx/--no-onnx",
        help="Accelerate Stage 2 neural inference with ONNX Runtime CPU.",
    ),
    seed: int = typer.Option(42, help="Deterministic tuning seed."),
) -> None:
    """Build and validation-tune the two-stage hybrid CascadeDetector WAF."""
    corpus = load_corpus(data_dir)
    if "val" not in corpus or not corpus["val"]:
        raise typer.BadParameter(f"No val.jsonl samples found in {data_dir}")

    s1 = load_detector(models_dir / stage1)
    s2 = load_detector(models_dir / stage2)
    s2.set_device("cpu")
    det = CascadeDetector(
        name="cascade_waf",
        stage1=s1,
        stage2=s2,
        deep_canonicalize=True,
        use_onnx=use_onnx,
        max_escalation_rate=max_escalation,
    )
    stats = det.tune_gate(corpus["val"], max_escalation_rate=max_escalation, seed=seed)
    det.save(output_dir)
    console.print(f"[green]Saved cascade_waf to[/green] {output_dir.resolve()} -> {stats}")


@app.command()
def benchmark(
    data_dir: Path = typer.Option(Path("data/corpus"), exists=True, help="Corpus directory."),
    models_dir: Path = typer.Option(
        Path("artifacts/models"),
        exists=True,
        help="Directory containing saved detector subdirectories.",
    ),
    output_dir: Path = typer.Option(Path("reports"), help="Output directory for reports/charts."),
    docs_figures_dir: Path | None = typer.Option(
        Path("docs/figures"),
        help="Optional directory to mirror batch_scaling.png.",
    ),
    threshold: float = typer.Option(0.5, min=0.0, max=1.0, help="Fallback block threshold."),
    use_calibrated: bool = typer.Option(
        True,
        "--use-calibrated/--no-calibrated",
        help="Use validation-tuned per-model thresholds.",
    ),
    run_ablations: bool = typer.Option(
        True,
        "--run-ablations/--no-ablations",
        help="Run Ablation A (canonicalization) and Ablation B (adv training).",
    ),
    batch_scaling: bool = typer.Option(
        True,
        "--batch-scaling/--no-batch-scaling",
        help="Profile batch sizes [1, 8, 32, 64] on CPU and GPU.",
    ),
    onnx: bool = typer.Option(
        True,
        "--onnx/--no-onnx",
        help="Export and benchmark neural detectors with ONNX Runtime CPU.",
    ),
    bootstrap: bool = typer.Option(
        True,
        "--bootstrap/--no-bootstrap",
        help="Compute stratified bootstrap 95% CIs and McNemar tests.",
    ),
    redteam: bool = typer.Option(
        True,
        "--redteam/--no-redteam",
        help="Run cross-model black-box adaptive evasion transferability benchmark.",
    ),
    redteam_budget: int = typer.Option(40, min=5, max=100, help="Max red-team queries per sample."),
    latency_runs: int = typer.Option(200, min=10, help="Single-request latency profile runs."),
    seed: int = typer.Option(42, help="Deterministic seed."),
) -> None:
    """Evaluate all saved models across L0 -> L3, calibration, cascade, ablations & red-team."""
    corpus = load_corpus(data_dir)
    if "test" not in corpus or not corpus["test"]:
        raise typer.BadParameter(f"No test.jsonl samples found in {data_dir}")

    model_dirs = _discover_models(models_dir)
    if not model_dirs:
        raise typer.BadParameter(f"No saved models found under {models_dir}")

    detectors = [load_detector(p) for p in model_dirs]
    harness = BenchmarkHarness(
        threshold=threshold,
        use_calibrated_thresholds=use_calibrated,
        latency_runs=latency_runs,
        run_batch_scaling=batch_scaling,
        run_onnx=onnx,
        run_ablations=run_ablations,
        run_bootstrap=bootstrap,
        run_redteam=redteam,
        redteam_budget=redteam_budget,
        seed=seed,
    )
    summary = harness.run(
        detectors,
        corpus["test"],
        output_dir=output_dir,
        dataset_dir=data_dir.as_posix(),
        train_samples=corpus.get("train"),
        val_samples=corpus.get("val"),
        docs_figures_dir=docs_figures_dir,
    )

    table = Table(title="WAFBench v3.0 Evaluation Summary")
    table.add_column("Model", style="cyan")
    table.add_column("L0 Macro-F1", justify="right")
    table.add_column("L3 Macro-F1", justify="right")
    table.add_column("ROC-AUC", justify="right")
    table.add_column("R@0.1%", justify="right")
    table.add_column("ECE", justify="right")
    table.add_column("CPU p95 (ms)", justify="right")
    table.add_column("Esc %", justify="right")

    for det in summary.detectors:
        l0 = det.levels["L0"]
        l3 = det.levels["L3"]
        ece_str = (
            f"{det.posthoc_calibration.ece_after:.3f}"
            if det.posthoc_calibration is not None
            else "—"
        )
        esc_str = f"{100.0 * det.escalation_rate:.1f}%" if det.escalation_rate is not None else "—"
        table.add_row(
            det.detector_name,
            f"{l0.macro_f1:.4f}",
            f"{l3.macro_f1:.4f}",
            f"{l0.roc_auc:.4f}",
            f"{l0.recall_at_fpr_0_1:.4f}",
            ece_str,
            f"{det.latency_cpu.p95_ms:.3f}",
            esc_str,
        )
    console.print(table)
    console.print(f"[green]Reports and charts written to[/green] {output_dir.resolve()}")


@app.command()
def redteam(
    models_dir: Path = typer.Option(Path("artifacts/models"), exists=True, help="Models dir."),
    data_dir: Path = typer.Option(Path("data/corpus"), exists=True, help="Corpus dir."),
    target: str = typer.Option("all", help="Target model name or 'all'."),
    budget: int = typer.Option(40, min=5, max=100, help="Query budget per attack sample."),
    depth: int = typer.Option(4, min=1, max=6, help="Maximum mutation composition depth."),
    samples_per_family: int = typer.Option(8, min=1, max=50, help="Samples per attack family."),
    output_dir: Path = typer.Option(Path("reports"), help="Output directory."),
    seed: int = typer.Option(42, help="Deterministic RNG seed."),
) -> None:
    """Run in-process black-box adaptive evasion and transferability benchmark."""
    corpus = load_corpus(data_dir)
    if "test" not in corpus or not corpus["test"]:
        raise typer.BadParameter(f"No test.jsonl samples found in {data_dir}")

    dirs = _discover_models(models_dir)
    loaded = [load_detector(p) for p in dirs]
    if target != "all":
        selected = [d for d in loaded if d.name == target]
        if not selected:
            raise typer.BadParameter(f"Target model '{target}' not found in {models_dir}")
    else:
        selected = loaded

    report_data = run_transfer_benchmark(
        selected,
        corpus["test"],
        max_queries=budget,
        max_depth=depth,
        samples_per_family=samples_per_family,
        seed=seed,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "redteam_transfer.json"
    json_path.write_text(report_data.model_dump_json(indent=2), encoding="utf-8")
    plot_evasion_transfer_matrix(
        report_data, output_dir / "figures" / "evasion_transfer_matrix.png"
    )

    table = Table(title=f"Black-Box Red-Team ASR (Q={budget}, D={depth})")
    table.add_column("Target", style="cyan")
    table.add_column("Init Blocked", justify="right")
    table.add_column("Evaded", justify="right")
    table.add_column("ASR", justify="right")
    table.add_column("Mean Queries", justify="right")
    for name in report_data.models:
        s = report_data.per_model_asr[name]
        table.add_row(
            name,
            str(s.initially_blocked),
            str(s.evaded_count),
            f"{100.0 * s.asr:.1f}%",
            f"{s.mean_queries:.1f}",
        )
    console.print(table)
    console.print(f"[green]Saved red-team report to[/green] {json_path.resolve()}")


@app.command()
def mutate(
    payload: str = typer.Argument(..., help="Input payload string to obfuscate."),
    level: int = typer.Option(2, min=0, max=3, help="Obfuscation severity level (0..3)."),
    family: str = typer.Option(
        "default", help="Attack family schedule (sqli/xss/ssrf/path_traversal/cmdi)."
    ),
    seed: int = typer.Option(42, help="Deterministic RNG seed."),
) -> None:
    """Apply deterministic L0 -> L3 obfuscation transforms to a payload string."""
    pipeline = ObfuscationPipeline()
    mutated, applied = pipeline.mutate_text(
        payload,
        level=ObfuscationLevel(level),
        seed=seed,
        family=family,
    )
    table = Table(title=f"Obfuscation Output (Level L{level}, Family={family})")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    table.add_row("Original", payload)
    table.add_row("Applied", ", ".join(applied) if applied else "(none)")
    table.add_row("Mutated", mutated)
    console.print(table)


@app.command()
def report(
    results_path: Path = typer.Option(
        Path("reports/benchmark_results.json"),
        exists=True,
        help="Path to benchmark_results.json.",
    ),
    output_dir: Path = typer.Option(Path("reports"), help="Output directory for report files."),
    docs_figures_dir: Path | None = typer.Option(
        Path("docs/figures"),
        help="Optional directory to mirror batch_scaling.png.",
    ),
) -> None:
    """Regenerate Markdown, LaTeX, and PNG charts from benchmark_results.json."""
    summary = BenchmarkSummary.model_validate(json.loads(results_path.read_text(encoding="utf-8")))
    md_path = output_dir / "benchmark_report.md"
    tex_path = output_dir / "benchmark_table.tex"
    generate_markdown_report(summary, md_path)
    generate_latex_table(summary, tex_path)
    plots = generate_all_plots(
        summary.detectors,
        output_dir / "figures",
        ablations=summary.ablations,
        transfer_report=summary.transfer_report,
        docs_figures_dir=docs_figures_dir,
    )
    console.print(f"[green]Markdown:[/green] {md_path}")
    console.print(f"[green]LaTeX:[/green] {tex_path}")
    for name, path in plots.items():
        console.print(f"[green]Plot ({name}):[/green] {path}")


@app.command()
def serve(
    model_dir: Path | None = typer.Option(
        None, exists=True, help="Single saved detector directory."
    ),
    models_dir: Path | None = typer.Option(
        None, exists=True, help="Directory of saved detectors for side-by-side playground."
    ),
    primary: str = typer.Option(
        "tfidf_lgbm", help="Primary detector name for /v1/score and middleware."
    ),
    host: str = typer.Option("127.0.0.1", help="Bind host."),
    port: int = typer.Option(8000, min=1, max=65535, help="Bind port."),
    threshold: float | None = typer.Option(None, min=0.0, max=1.0, help="Override threshold."),
    enforce: bool = typer.Option(False, help="Block flagged requests with HTTP 403."),
) -> None:
    """Launch FastAPI inference server, interactive playground, red-team & telemetry UI."""
    if model_dir is None and models_dir is None:
        raise typer.BadParameter("Provide either --model-dir or --models-dir.")

    extra_detectors = []
    if models_dir is not None:
        dirs = _discover_models(models_dir)
        if not dirs:
            raise typer.BadParameter(f"No saved models found under {models_dir}")
        loaded = [load_detector(p) for p in dirs]
        detector = next((d for d in loaded if d.name == primary), loaded[0])
        extra_detectors = [d for d in loaded if d is not detector]
    else:
        assert model_dir is not None
        detector = load_detector(model_dir)

    console.print(
        f"[green]Serving[/green] `{detector.name}` (+{len(extra_detectors)} comparison model(s)) "
        f"at http://{host}:{port} (enforce={enforce})"
    )
    api = create_app(
        detector,
        extra_detectors=extra_detectors,
        threshold=threshold,
        enforce=enforce,
    )
    uvicorn.run(api, host=host, port=port)


@app.command()
def proxy(
    upstream: str = typer.Option(
        ..., help="Fixed upstream origin URL (e.g. http://127.0.0.1:9000)."
    ),
    models_dir: Path = typer.Option(
        Path("artifacts/models"), exists=True, help="Directory of saved detectors."
    ),
    primary: str = typer.Option("cascade_waf", help="Detector guarding proxied traffic."),
    mode: str = typer.Option("block", help="Proxy mode: 'block' or 'shadow'."),
    host: str = typer.Option("127.0.0.1", help="Bind host."),
    port: int = typer.Option(8080, min=1, max=65535, help="Bind port."),
    audit_log: Path = typer.Option(Path("logs/waf_audit.jsonl"), help="JSONL audit log path."),
) -> None:
    """Launch live HTTP reverse-proxy WAF with /_waf/ telemetry & playground UI."""
    if mode not in ("block", "shadow"):
        raise typer.BadParameter("--mode must be 'block' or 'shadow'.")
    eff_mode: Literal["block", "shadow"] = "block" if mode == "block" else "shadow"
    dirs = _discover_models(models_dir)
    if not dirs:
        raise typer.BadParameter(f"No saved models found under {models_dir}")
    loaded = [load_detector(p) for p in dirs]
    detector = next((d for d in loaded if d.name == primary), loaded[0])
    extra = [d for d in loaded if d is not detector]
    console.print(
        f"[green]Proxying[/green] http://{host}:{port} -> {upstream} "
        f"(model={detector.name}, mode={eff_mode}, dashboard=http://{host}:{port}/_waf/)"
    )
    api = create_proxy_app(
        upstream,
        detector,
        extra_detectors=extra,
        mode=eff_mode,
        audit_log_path=audit_log,
    )
    uvicorn.run(api, host=host, port=port)


if __name__ == "__main__":
    app()
