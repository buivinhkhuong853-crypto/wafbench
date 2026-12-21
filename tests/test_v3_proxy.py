"""Tests for live HTTP reverse-proxy WAF (block/shadow), audit logs & red-team API."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from wafbench.models import RuleRegexDetector
from wafbench.serve import create_app, create_proxy_app
from wafbench.serve.echo_upstream import app as echo_app


def test_proxy_rejects_invalid_upstream_url() -> None:
    det = RuleRegexDetector(name="rules")
    with pytest.raises(ValueError, match="Invalid upstream URL"):
        create_proxy_app("ftp://bad.invalid", det)
    with pytest.raises(ValueError, match="query or fragment"):
        create_proxy_app("http://127.0.0.1:9000/?x=1", det)


def test_proxy_block_and_shadow_modes_with_audit_log(tmp_path: Path) -> None:
    det = RuleRegexDetector(name="rules_proxy")
    audit_path = tmp_path / "logs" / "waf_audit.jsonl"
    transport = httpx.ASGITransport(app=echo_app)

    # Block mode: benign forwarded, attack blocked with 403.
    block_app = create_proxy_app(
        "http://upstream.local",
        det,
        mode="block",
        audit_log_path=audit_path,
        transport=transport,
    )
    client = TestClient(block_app)

    dash = client.get("/_waf/")
    assert dash.status_code == 200
    assert "Adaptive Red-Teamer" in dash.text
    assert "Live Telemetry" in dash.text

    ok = client.get("/api/items?q=widgets")
    assert ok.status_code == 200
    assert ok.json()["upstream"] == "wafbench-echo"
    assert ok.headers["x-wafbench-verdict"] == "allow"

    blk = client.get("/api/preview?text=<script>bench_mark(1)</script>")
    assert blk.status_code == 403
    body = blk.json()
    assert body["verdict"] == "block"
    assert body["attack_family"] == "xss"
    assert len(body["request_id"]) >= 8

    tel = client.get("/_waf/telemetry").json()
    assert tel["total"] == 2
    assert tel["allowed"] == 1
    assert tel["blocked"] == 1
    assert len(tel["recent"]) == 2

    lines = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert {ln["verdict"] for ln in lines} == {"allow", "block"}

    # Shadow mode: attack is logged & tagged but forwarded to upstream (200).
    shadow_app = create_proxy_app(
        "http://upstream.local",
        det,
        mode="shadow",
        audit_log_path=tmp_path / "shadow.jsonl",
        transport=transport,
    )
    s_client = TestClient(shadow_app)
    s_resp = s_client.get("/api/preview?text=<script>bench_mark(1)</script>")
    assert s_resp.status_code == 200
    assert s_resp.json()["upstream"] == "wafbench-echo"
    assert s_resp.headers["x-wafbench-verdict"] == "block"
    assert s_resp.headers["x-wafbench-mode"] == "shadow"


def test_serve_redteam_and_telemetry_endpoints() -> None:
    det = RuleRegexDetector(name="rules_rt")
    client = TestClient(create_app(det))

    rt = client.post(
        "/v1/redteam",
        json={
            "raw_http": "GET /search?q=1' UNION SELECT bench_col FROM bench_tbl -- HTTP/1.1\r\n"
            "Host: a.invalid\r\n\r\n",
            "target_model": "rules_rt",
            "family": "sqli",
            "max_queries": 15,
            "max_depth": 3,
        },
    )
    assert rt.status_code == 200
    data = rt.json()
    assert data["queries_used"] <= 15
    assert data["evaded"] is True

    tel = client.get("/v1/telemetry")
    assert tel.status_code == 200
    assert "total" in tel.json()
