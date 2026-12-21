"""Production-style HTTP reverse-proxy WAF backed by a fixed upstream origin."""

from __future__ import annotations

import time
import urllib.parse
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse

from wafbench import __version__
from wafbench.eval.explain import sliding_window_occlusion_saliency
from wafbench.models.base import BaseDetector
from wafbench.models.cascade import CascadeDetector
from wafbench.obfuscation import ObfuscationLevel, ObfuscationPipeline
from wafbench.parsing import HttpRequestParser
from wafbench.redteam import AdaptiveEvader
from wafbench.serve.metrics_store import PrometheusMetricsStore
from wafbench.serve.playground import render_playground_html
from wafbench.serve.schemas import (
    CompareModelResult,
    CompareRequest,
    CompareResponse,
    HealthResponse,
    ModelInfoSchema,
    MutateRequest,
    MutateResponse,
    RedTeamRunRequest,
    TokenHighlightSchema,
)
from wafbench.serve.telemetry import WafTelemetryStore
from wafbench.types import EvasionResult, RawHttpRequest

ProxyMode = Literal["block", "shadow"]

# RFC 9110 Section 7.6.1 hop-by-hop headers stripped during proxying.
_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)


def _validate_upstream_url(upstream_url: str) -> str:
    parsed = urllib.parse.urlsplit(upstream_url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(
            f"Invalid upstream URL '{upstream_url}'. Must include http(s):// scheme and host."
        )
    if parsed.query or parsed.fragment:
        raise ValueError("Upstream URL must be a fixed origin/base path without query or fragment.")
    return upstream_url.rstrip("/")


def _filter_headers(headers: dict[str, str]) -> dict[str, str]:
    conn_tokens = {
        tok.strip().lower() for tok in headers.get("connection", "").split(",") if tok.strip()
    }
    return {
        k: v
        for k, v in headers.items()
        if k.lower() not in _HOP_BY_HOP_HEADERS and k.lower() not in conn_tokens
    }


def create_proxy_app(
    upstream_url: str,
    detector: BaseDetector,
    *,
    extra_detectors: Sequence[BaseDetector] | None = None,
    mode: ProxyMode = "block",
    threshold: float | None = None,
    audit_log_path: str | Path | None = "logs/waf_audit.jsonl",
    timeout_s: float = 10.0,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Create a FastAPI reverse-proxy WAF forwarding strictly to ``upstream_url``."""
    fixed_upstream = _validate_upstream_url(upstream_url)
    if mode not in ("block", "shadow"):
        raise ValueError(f"Unsupported proxy mode '{mode}'. Use 'block' or 'shadow'.")

    primary_thr = detector.calibrated_threshold if threshold is None else threshold
    edge_parser = HttpRequestParser(deep_canonicalize=False)
    deep_parser = HttpRequestParser(deep_canonicalize=True)
    pipeline = ObfuscationPipeline()

    all_detectors: list[BaseDetector] = [detector]
    if extra_detectors:
        seen = {detector.name}
        for extra in extra_detectors:
            if extra.name not in seen:
                all_detectors.append(extra)
                seen.add(extra.name)

    metrics = PrometheusMetricsStore(detector.name, detector.footprint_mb())
    telemetry = WafTelemetryStore(audit_log_path=audit_log_path)

    app = FastAPI(
        title="WAFBench Reverse-Proxy WAF",
        version=__version__,
        description=f"Live reverse-proxy WAF ({mode} mode) guarding {fixed_upstream}",
    )

    @app.get("/_waf/", response_class=HTMLResponse)
    @app.get("/_waf", response_class=HTMLResponse)
    async def waf_dashboard() -> HTMLResponse:
        return HTMLResponse(content=render_playground_html(api_prefix="/_waf"))

    @app.get("/_waf/health", response_model=HealthResponse)
    async def waf_health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_name=detector.name,
            model_type=detector.model_type,
            device=detector.device_info(),
            threshold=primary_thr,
            enforce_mode=(mode == "block"),
            parameter_count=detector.parameter_count(),
            footprint_mb=round(detector.footprint_mb(), 4),
        )

    @app.get("/_waf/metrics", response_class=PlainTextResponse)
    async def waf_metrics() -> PlainTextResponse:
        return PlainTextResponse(
            content=metrics.render(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.get("/_waf/telemetry")
    async def waf_telemetry() -> dict[str, Any]:
        snap = telemetry.snapshot()
        snap["mode"] = mode
        snap["upstream"] = fixed_upstream
        return snap

    @app.get("/_waf/models", response_model=list[ModelInfoSchema])
    async def waf_models() -> list[ModelInfoSchema]:
        return [
            ModelInfoSchema(
                name=d.name,
                model_type=d.model_type,
                device=d.device_info(),
                threshold=primary_thr if d is detector else d.calibrated_threshold,
                parameter_count=d.parameter_count(),
                footprint_mb=round(d.footprint_mb(), 4),
            )
            for d in all_detectors
        ]

    @app.post("/_waf/mutate", response_model=MutateResponse)
    async def waf_mutate(payload: MutateRequest) -> MutateResponse:
        parsed = edge_parser.parse(payload.raw_http)
        req = RawHttpRequest(
            method=parsed.method,
            path=parsed.path,
            query=parsed.raw_query,
            http_version=parsed.http_version,
            headers=parsed.headers,
            body=parsed.body,
        )
        mutated, applied = pipeline.mutate_request(
            req,
            level=ObfuscationLevel(payload.level),
            seed=payload.seed,
            family=payload.family,
        )
        return MutateResponse(
            original_raw_http=payload.raw_http,
            mutated_raw_http=mutated.to_wire_text(),
            level=payload.level,
            family=payload.family,
            transforms=applied,
        )

    @app.post("/_waf/compare", response_model=CompareResponse)
    async def waf_compare(payload: CompareRequest) -> CompareResponse:
        t_start = time.perf_counter()
        edge_parsed = edge_parser.parse(payload.raw_http)
        deep_parsed = deep_parser.parse(payload.raw_http)
        active = deep_parsed if payload.deep_canonicalize else edge_parsed

        results: list[CompareModelResult] = []
        for det in all_detectors:
            det_thr = primary_thr if det is detector else det.calibrated_threshold
            t0 = time.perf_counter()
            pred = det.predict(active, threshold=det_thr, include_explanation=False)
            highlights_raw = []
            if payload.explain:
                if payload.explain_method == "occlusion" or (
                    payload.explain_method == "auto"
                    and det.model_type in ("char_cnn", "tiny_transformer")
                ):
                    highlights_raw = sliding_window_occlusion_saliency(
                        det, active, top_k=payload.top_k
                    )
                else:
                    highlights_raw = det.explain(active, top_k=payload.top_k)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            results.append(
                CompareModelResult(
                    model_name=det.name,
                    model_type=det.model_type,
                    verdict=pred.verdict,
                    attack_family=pred.attack_family,
                    risk_score=pred.risk_score,
                    threshold=round(det_thr, 4),
                    latency_ms=round(elapsed_ms, 4),
                    class_probabilities=pred.class_probabilities,
                    highlights=[
                        TokenHighlightSchema(
                            start=h.start,
                            end=h.end,
                            text=h.text,
                            weight=h.weight,
                            reason=h.reason,
                        )
                        for h in highlights_raw[: payload.top_k]
                    ],
                )
            )
        return CompareResponse(
            edge_canonical=edge_parsed.canonical_text,
            deep_canonical=deep_parsed.canonical_text,
            anomalies=edge_parsed.anomalies,
            deep_canonicalize_used=payload.deep_canonicalize,
            total_latency_ms=round((time.perf_counter() - t_start) * 1000.0, 4),
            results=results,
        )

    @app.post("/_waf/redteam", response_model=EvasionResult)
    async def waf_redteam(payload: RedTeamRunRequest) -> EvasionResult:
        target = next((d for d in all_detectors if d.name == payload.target_model), None)
        if target is None:
            raise HTTPException(
                status_code=404, detail=f"Model '{payload.target_model}' not loaded."
            )
        evader = AdaptiveEvader(
            max_queries=payload.max_queries,
            max_depth=payload.max_depth,
            deep_canonicalize=payload.deep_canonicalize,
            seed=payload.seed,
        )
        return evader.evade_raw_http(target, payload.raw_http, family=payload.family)

    @app.api_route(
        "/{full_path:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"],
    )
    async def reverse_proxy(request: Request, full_path: str) -> Response:
        req_id = uuid.uuid4().hex[:12]
        body_bytes = await request.body()
        body_text = body_bytes.decode("utf-8", errors="replace")
        raw_req = RawHttpRequest(
            method=request.method,
            path=f"/{full_path}",
            query=request.url.query,
            headers=dict(request.headers),
            body=body_text,
        )
        parsed = edge_parser.parse(raw_req)
        t0 = time.perf_counter()
        escalated = isinstance(detector, CascadeDetector) and detector.was_escalated(parsed)
        pred = detector.predict(parsed, threshold=primary_thr, include_explanation=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        metrics.record(pred.verdict, pred.attack_family, elapsed_ms)
        telemetry.record(
            request_id=req_id,
            method=request.method,
            path=f"/{full_path}",
            mode=mode,
            verdict=pred.verdict,
            attack_family=pred.attack_family,
            risk_score=pred.risk_score,
            latency_ms=elapsed_ms,
            escalated=escalated,
            model_name=detector.name,
            anomalies=pred.anomalies,
        )

        waf_headers = {
            "X-WAFBench-Request-Id": req_id,
            "X-WAFBench-Mode": mode,
            "X-WAFBench-Verdict": pred.verdict,
            "X-WAFBench-Family": pred.attack_family,
            "X-WAFBench-Risk": f"{pred.risk_score:.4f}",
            "X-WAFBench-Latency-Ms": f"{elapsed_ms:.3f}",
            "X-WAFBench-Escalated": "true" if escalated else "false",
        }

        if mode == "block" and pred.verdict == "block":
            return JSONResponse(
                status_code=403,
                content={
                    "error": "Blocked by WAFBench Reverse-Proxy WAF",
                    "request_id": req_id,
                    "verdict": pred.verdict,
                    "attack_family": pred.attack_family,
                    "risk_score": pred.risk_score,
                    "latency_ms": round(elapsed_ms, 4),
                    "model": detector.name,
                },
                headers=waf_headers,
            )

        # Forward strictly to fixed upstream origin (prevents open-proxy SSRF).
        target_url = f"{fixed_upstream}/{full_path}"
        if request.url.query:
            target_url = f"{target_url}?{request.url.query}"
        fwd_headers = _filter_headers(dict(request.headers))
        fwd_headers.update(waf_headers)

        try:
            async with httpx.AsyncClient(
                timeout=timeout_s,
                transport=transport,
                follow_redirects=False,
            ) as client:
                up_resp = await client.request(
                    method=request.method,
                    url=target_url,
                    headers=fwd_headers,
                    content=body_bytes,
                )
        except httpx.TimeoutException:
            return JSONResponse(
                status_code=504,
                content={"error": "Upstream timeout", "request_id": req_id},
                headers=waf_headers,
            )
        except httpx.RequestError as exc:
            return JSONResponse(
                status_code=502,
                content={"error": f"Upstream error: {exc}", "request_id": req_id},
                headers=waf_headers,
            )

        resp_headers = _filter_headers(dict(up_resp.headers))
        resp_headers.update(waf_headers)
        return Response(
            content=up_resp.content,
            status_code=up_resp.status_code,
            headers=resp_headers,
        )

    return app
