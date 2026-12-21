"""FastAPI application factory with scoring API, playground, red-team & telemetry."""

from __future__ import annotations

import time
import uuid
from collections.abc import Sequence
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse

from wafbench import __version__
from wafbench.eval.explain import sliding_window_occlusion_saliency
from wafbench.models.base import BaseDetector
from wafbench.models.cascade import CascadeDetector
from wafbench.obfuscation import ObfuscationLevel, ObfuscationPipeline
from wafbench.parsing import HttpRequestParser
from wafbench.redteam import AdaptiveEvader
from wafbench.serve.metrics_store import PrometheusMetricsStore
from wafbench.serve.middleware import LiveWafMiddleware
from wafbench.serve.playground import render_playground_html
from wafbench.serve.schemas import (
    BatchScoreRequest,
    BatchScoreResponse,
    CompareModelResult,
    CompareRequest,
    CompareResponse,
    HealthResponse,
    ModelInfoSchema,
    MutateRequest,
    MutateResponse,
    RedTeamRunRequest,
    ScoreRequest,
    ScoreResponse,
    TokenHighlightSchema,
)
from wafbench.serve.telemetry import WafTelemetryStore
from wafbench.types import EvasionResult, ParsedHttpRequest, RawHttpRequest

_SKIP_PATHS_EXTRA = frozenset(
    {"/", "/v1/models", "/v1/mutate", "/v1/compare", "/v1/redteam", "/v1/telemetry"}
)


def _parse_score_item(parser: HttpRequestParser, item: ScoreRequest) -> ParsedHttpRequest:
    if item.raw_http is not None:
        return parser.parse(item.raw_http)
    if item.request is not None:
        return parser.parse(item.request)
    raise HTTPException(
        status_code=422,
        detail="Each score item must provide either 'raw_http' or 'request'.",
    )


def create_app(
    detector: BaseDetector,
    *,
    extra_detectors: Sequence[BaseDetector] | None = None,
    parser: HttpRequestParser | None = None,
    threshold: float | None = None,
    enforce: bool = False,
) -> FastAPI:
    """Create a configured FastAPI inference server with interactive playground."""
    http_parser = parser or HttpRequestParser(deep_canonicalize=False)
    deep_parser = HttpRequestParser(deep_canonicalize=True)
    pipeline = ObfuscationPipeline()
    primary_threshold = detector.calibrated_threshold if threshold is None else threshold

    all_detectors: list[BaseDetector] = [detector]
    if extra_detectors:
        seen = {detector.name}
        for extra in extra_detectors:
            if extra.name not in seen:
                all_detectors.append(extra)
                seen.add(extra.name)

    metrics = PrometheusMetricsStore(
        model_name=detector.name,
        footprint_mb=detector.footprint_mb(),
    )
    telemetry = WafTelemetryStore(audit_log_path=None)

    app = FastAPI(
        title="WAFBench Inference Server",
        version=__version__,
        description=(
            "Real-time HTTP request anomaly scoring, side-by-side playground, "
            "adaptive red-teamer, and Prometheus metrics."
        ),
    )

    class _PlaygroundSafeMiddleware(LiveWafMiddleware):
        async def dispatch(self, request: Request, call_next: Any) -> Any:
            if request.url.path in _SKIP_PATHS_EXTRA:
                return await call_next(request)
            return await super().dispatch(request, call_next)

    app.add_middleware(
        _PlaygroundSafeMiddleware,
        detector=detector,
        parser=http_parser,
        metrics=metrics,
        threshold=primary_threshold,
        enforce=enforce,
    )

    @app.get("/", response_class=HTMLResponse)
    async def playground() -> HTMLResponse:
        return HTMLResponse(content=render_playground_html(api_prefix="/v1"))

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_name=detector.name,
            model_type=detector.model_type,
            device=detector.device_info(),
            threshold=primary_threshold,
            enforce_mode=enforce,
            parameter_count=detector.parameter_count(),
            footprint_mb=round(detector.footprint_mb(), 4),
        )

    @app.get("/v1/health", response_model=HealthResponse)
    async def health_v1() -> HealthResponse:
        return await health()

    @app.get("/v1/models", response_model=list[ModelInfoSchema])
    async def list_models() -> list[ModelInfoSchema]:
        return [
            ModelInfoSchema(
                name=d.name,
                model_type=d.model_type,
                device=d.device_info(),
                threshold=primary_threshold if d is detector else d.calibrated_threshold,
                parameter_count=d.parameter_count(),
                footprint_mb=round(d.footprint_mb(), 4),
            )
            for d in all_detectors
        ]

    @app.get("/v1/telemetry")
    async def get_telemetry() -> dict[str, Any]:
        snap = telemetry.snapshot()
        snap["mode"] = "enforce" if enforce else "monitor"
        return snap

    @app.get("/metrics", response_class=PlainTextResponse)
    async def prometheus_metrics() -> PlainTextResponse:
        return PlainTextResponse(
            content=metrics.render(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.get("/v1/metrics", response_class=PlainTextResponse)
    async def prometheus_metrics_v1() -> PlainTextResponse:
        return await prometheus_metrics()

    @app.post("/v1/mutate", response_model=MutateResponse)
    async def mutate_live(payload: MutateRequest) -> MutateResponse:
        parsed = http_parser.parse(payload.raw_http)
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

    @app.post("/v1/compare", response_model=CompareResponse)
    async def compare_models(payload: CompareRequest) -> CompareResponse:
        t_start = time.perf_counter()
        edge_parsed = http_parser.parse(payload.raw_http)
        deep_parsed = deep_parser.parse(payload.raw_http)
        active_parsed = deep_parsed if payload.deep_canonicalize else edge_parsed

        results: list[CompareModelResult] = []
        for det in all_detectors:
            det_thr = primary_threshold if det is detector else det.calibrated_threshold
            t0 = time.perf_counter()
            escalated = isinstance(det, CascadeDetector) and det.was_escalated(active_parsed)
            pred = det.predict(
                active_parsed,
                threshold=det_thr,
                include_explanation=False,
            )
            hl_raw = []
            if payload.explain:
                if payload.explain_method == "occlusion" or (
                    payload.explain_method == "auto"
                    and det.model_type in ("char_cnn", "tiny_transformer")
                ):
                    hl_raw = sliding_window_occlusion_saliency(
                        det, active_parsed, top_k=payload.top_k
                    )
                else:
                    hl_raw = det.explain(active_parsed, top_k=payload.top_k)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if det is detector:
                telemetry.record(
                    request_id=uuid.uuid4().hex[:12],
                    method=edge_parsed.method,
                    path=edge_parsed.path,
                    mode="compare",
                    verdict=pred.verdict,
                    attack_family=pred.attack_family,
                    risk_score=pred.risk_score,
                    latency_ms=elapsed_ms,
                    escalated=escalated,
                    model_name=det.name,
                    anomalies=pred.anomalies,
                )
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
                        for h in hl_raw[: payload.top_k]
                    ],
                )
            )
        total_ms = (time.perf_counter() - t_start) * 1000.0
        return CompareResponse(
            edge_canonical=edge_parsed.canonical_text,
            deep_canonical=deep_parsed.canonical_text,
            anomalies=edge_parsed.anomalies,
            deep_canonicalize_used=payload.deep_canonicalize,
            total_latency_ms=round(total_ms, 4),
            results=results,
        )

    @app.post("/v1/redteam", response_model=EvasionResult)
    async def run_redteam(payload: RedTeamRunRequest) -> EvasionResult:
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

    @app.post("/v1/score", response_model=ScoreResponse)
    async def score(payload: ScoreRequest) -> ScoreResponse:
        parsed = _parse_score_item(http_parser, payload)
        eff_threshold = payload.threshold if payload.threshold is not None else primary_threshold
        t0 = time.perf_counter()
        escalated = isinstance(detector, CascadeDetector) and detector.was_escalated(parsed)
        pred = detector.predict(
            parsed,
            threshold=eff_threshold,
            include_explanation=payload.explain,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        metrics.record(pred.verdict, pred.attack_family, elapsed_ms)
        telemetry.record(
            request_id=uuid.uuid4().hex[:12],
            method=parsed.method,
            path=parsed.path,
            mode="score",
            verdict=pred.verdict,
            attack_family=pred.attack_family,
            risk_score=pred.risk_score,
            latency_ms=elapsed_ms,
            escalated=escalated,
            model_name=detector.name,
            anomalies=pred.anomalies,
        )

        highlights = [
            TokenHighlightSchema(
                start=h.start,
                end=h.end,
                text=h.text,
                weight=h.weight,
                reason=h.reason,
            )
            for h in pred.highlights[: payload.top_k]
        ]
        return ScoreResponse(
            verdict=pred.verdict,
            attack_family=pred.attack_family,
            risk_score=pred.risk_score,
            class_probabilities=pred.class_probabilities,
            latency_ms=round(elapsed_ms, 4),
            model_name=detector.name,
            anomalies=pred.anomalies,
            highlights=highlights,
        )

    @app.post("/v1/batch", response_model=BatchScoreResponse)
    async def batch_score(payload: BatchScoreRequest) -> BatchScoreResponse:
        t0 = time.perf_counter()
        parsed_items = [_parse_score_item(http_parser, item) for item in payload.items]
        eff_threshold = payload.threshold if payload.threshold is not None else primary_threshold
        preds = detector.predict_batch(
            parsed_items,
            threshold=eff_threshold,
            include_explanation=False,
        )
        results: list[ScoreResponse] = []
        for item, pred in zip(payload.items, preds, strict=True):
            highlights: list[TokenHighlightSchema] = []
            if item.explain:
                idx = len(results)
                raw_hl = detector.explain(parsed_items[idx], top_k=item.top_k)
                highlights = [
                    TokenHighlightSchema(
                        start=h.start,
                        end=h.end,
                        text=h.text,
                        weight=h.weight,
                        reason=h.reason,
                    )
                    for h in raw_hl
                ]
            metrics.record(pred.verdict, pred.attack_family, pred.latency_ms)
            results.append(
                ScoreResponse(
                    verdict=pred.verdict,
                    attack_family=pred.attack_family,
                    risk_score=pred.risk_score,
                    class_probabilities=pred.class_probabilities,
                    latency_ms=pred.latency_ms,
                    model_name=detector.name,
                    anomalies=pred.anomalies,
                    highlights=highlights,
                )
            )
        total_ms = (time.perf_counter() - t0) * 1000.0
        return BatchScoreResponse(
            results=results,
            total_latency_ms=round(total_ms, 4),
            count=len(results),
        )

    @app.get("/protected/echo")
    async def protected_echo(request: Request) -> dict[str, Any]:
        """Sample protected endpoint exercised by ``LiveWafMiddleware``."""
        return {
            "status": "reached",
            "path": request.url.path,
            "query": request.url.query,
        }

    return app
