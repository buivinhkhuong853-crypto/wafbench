"""API contract and middleware tests for the FastAPI inference server."""

from __future__ import annotations

from fastapi.testclient import TestClient

from wafbench.models import ClassicalMLDetector, RuleRegexDetector
from wafbench.serve import create_app
from wafbench.types import ParsedHttpRequest


def _make_client(*, enforce: bool = False) -> TestClient:
    detector = RuleRegexDetector(name="rules_api")
    app = create_app(detector, threshold=0.5, enforce=enforce)
    return TestClient(app)


def test_health_endpoint() -> None:
    client = _make_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_name"] == "rules_api"
    assert body["enforce_mode"] is False


def test_score_and_metrics_endpoints() -> None:
    client = _make_client()
    attack_resp = client.post(
        "/v1/score",
        json={
            "raw_http": (
                "GET /search?q=1' UNION SELECT bench_col FROM bench_tbl -- HTTP/1.1\r\n"
                "Host: app.example.invalid\r\n\r\n"
            ),
            "explain": True,
        },
    )
    assert attack_resp.status_code == 200
    attack = attack_resp.json()
    assert attack["verdict"] == "block"
    assert attack["attack_family"] == "sqli"
    assert attack["risk_score"] >= 0.5
    assert len(attack["highlights"]) >= 1

    benign_resp = client.post(
        "/v1/score",
        json={
            "request": {
                "method": "GET",
                "path": "/api/v1/items",
                "query": "q=widgets&page=1",
                "headers": {"Host": "app.example.invalid"},
            }
        },
    )
    assert benign_resp.status_code == 200
    assert benign_resp.json()["verdict"] == "allow"

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    text = metrics_resp.text
    assert "wafbench_requests_total" in text
    assert "wafbench_inference_latency_ms_bucket" in text
    assert "wafbench_model_footprint_bytes" in text


def test_batch_endpoint() -> None:
    client = _make_client()
    resp = client.post(
        "/v1/batch",
        json={
            "items": [
                {"raw_http": "GET /items?q=normal HTTP/1.1\r\nHost: a.invalid\r\n\r\n"},
                {
                    "raw_http": (
                        "GET /preview?x=<script>bench_mark(1)</script> HTTP/1.1\r\n"
                        "Host: a.invalid\r\n\r\n"
                    ),
                    "explain": True,
                },
            ]
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 2
    assert data["results"][0]["verdict"] == "allow"
    assert data["results"][1]["verdict"] == "block"
    assert data["results"][1]["attack_family"] == "xss"


def test_middleware_monitor_vs_enforce_mode() -> None:
    monitor_client = _make_client(enforce=False)
    r_mon = monitor_client.get("/protected/echo?q=<script>bench_mark(1)</script>")
    assert r_mon.status_code == 200
    assert r_mon.headers["x-wafbench-verdict"] == "block"
    assert r_mon.headers["x-wafbench-family"] == "xss"

    enforce_client = _make_client(enforce=True)
    r_ok = enforce_client.get("/protected/echo?q=alpha")
    assert r_ok.status_code == 200
    assert r_ok.headers["x-wafbench-verdict"] == "allow"

    r_blk = enforce_client.get("/protected/echo?q=<script>bench_mark(1)</script>")
    assert r_blk.status_code == 403
    assert r_blk.json()["attack_family"] == "xss"


def test_playground_html_and_multi_model_endpoints(
    small_parsed_train: tuple[list[ParsedHttpRequest], list[int]],
) -> None:
    x_train, y_train = small_parsed_train
    primary = RuleRegexDetector(name="rules_primary")
    secondary = ClassicalMLDetector(
        name="tfidf_lr_side",
        classifier_type="logistic_regression",
        max_word_features=500,
        max_char_features=1000,
    )
    secondary.fit(x_train, y_train)
    app = create_app(primary, extra_detectors=[secondary])
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert "WAFBench Interactive Playground" in home.text
    # Ensure inline <script> block is closed exactly once (no unescaped </script> in presets).
    assert home.text.lower().count("</script>") == 1
    for preset_name in (
        "Benign API Call",
        "Obfuscated SQLi",
        "Polyglot XSS",
        "SSRF Internal Probe",
        "Path Traversal",
    ):
        assert preset_name in home.text

    models = client.get("/v1/models")
    assert models.status_code == 200
    names = [m["name"] for m in models.json()]
    assert names == ["rules_primary", "tfidf_lr_side"]

    mut = client.post(
        "/v1/mutate",
        json={
            "raw_http": "GET /search?q=1' UNION SELECT bench_col FROM bench_tbl HTTP/1.1\r\n"
            "Host: a.invalid\r\n\r\n",
            "level": 3,
            "family": "sqli",
            "seed": 42,
        },
    )
    assert mut.status_code == 200
    mut_data = mut.json()
    assert len(mut_data["transforms"]) >= 3

    cmp = client.post(
        "/v1/compare",
        json={
            "raw_http": mut_data["mutated_raw_http"],
            "deep_canonicalize": True,
            "explain": True,
        },
    )
    assert cmp.status_code == 200
    cmp_data = cmp.json()
    assert len(cmp_data["results"]) == 2
    assert "UNION" in cmp_data["deep_canonical"].upper()
    assert any(
        r["model_name"] == "rules_primary" and r["verdict"] == "block" for r in cmp_data["results"]
    )
