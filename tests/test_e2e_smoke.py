"""End-to-end smoke test covering generate -> train -> benchmark -> report -> serve."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from wafbench.cli.main import app as cli_app
from wafbench.models import load_detector
from wafbench.serve import create_app


def test_e2e_cli_pipeline_and_serve(tmp_path: Path) -> None:
    runner = CliRunner()
    corpus_dir = tmp_path / "corpus"
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    cfg_path = tmp_path / "smoke.yaml"
    cfg_path.write_text(
        "experiment_name: smoke\n"
        "seed: 42\n"
        "models:\n"
        "  - name: rules\n"
        "    model_type: rules\n"
        "  - name: tfidf_lr\n"
        "    model_type: classical\n"
        "    params:\n"
        "      classifier_type: logistic_regression\n"
        "      max_word_features: 1000\n"
        "      max_char_features: 2000\n",
        encoding="utf-8",
    )

    gen = runner.invoke(
        cli_app,
        [
            "generate",
            "--output-dir",
            str(corpus_dir),
            "--train-size",
            "120",
            "--val-size",
            "40",
            "--test-size",
            "80",
            "--seed",
            "42",
        ],
    )
    assert gen.exit_code == 0, gen.output

    trn = runner.invoke(
        cli_app,
        [
            "train",
            "--config",
            str(cfg_path),
            "--data-dir",
            str(corpus_dir),
            "--output-dir",
            str(models_dir),
        ],
    )
    assert trn.exit_code == 0, trn.output

    bmk = runner.invoke(
        cli_app,
        [
            "benchmark",
            "--data-dir",
            str(corpus_dir),
            "--models-dir",
            str(models_dir),
            "--output-dir",
            str(reports_dir),
            "--latency-runs",
            "12",
            "--no-ablations",
            "--no-batch-scaling",
            "--no-onnx",
            "--no-bootstrap",
            "--no-redteam",
        ],
    )
    assert bmk.exit_code == 0, bmk.output
    assert (reports_dir / "benchmark_results.json").exists()
    assert (reports_dir / "benchmark_report.md").exists()
    assert (reports_dir / "benchmark_table.tex").exists()
    assert (reports_dir / "figures" / "roc_curves.png").exists()
    assert (reports_dir / "figures" / "obfuscation_degradation.png").exists()
    assert (reports_dir / "figures" / "latency_vs_f1.png").exists()

    rep = runner.invoke(
        cli_app,
        [
            "report",
            "--results-path",
            str(reports_dir / "benchmark_results.json"),
            "--output-dir",
            str(reports_dir / "regen"),
        ],
    )
    assert rep.exit_code == 0, rep.output
    assert (reports_dir / "regen" / "benchmark_report.md").exists()

    # Load trained model artifact and verify FastAPI scoring works.
    detector = load_detector(models_dir / "tfidf_lr")
    client = TestClient(create_app(detector))
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["model_name"] == "tfidf_lr"
