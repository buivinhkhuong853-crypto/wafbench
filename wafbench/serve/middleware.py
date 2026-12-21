"""FastAPI/Starlette middleware for live HTTP request scoring and enforcement."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

from wafbench.models.base import BaseDetector
from wafbench.parsing import HttpRequestParser
from wafbench.serve.metrics_store import PrometheusMetricsStore
from wafbench.types import RawHttpRequest

_SKIP_PATHS = frozenset({"/health", "/metrics", "/v1/score", "/v1/batch", "/docs", "/openapi.json"})


class LiveWafMiddleware(BaseHTTPMiddleware):
    """Inspects live incoming HTTP requests and annotates or blocks them."""

    def __init__(
        self,
        app: ASGIApp,
        detector: BaseDetector,
        parser: HttpRequestParser,
        metrics: PrometheusMetricsStore,
        *,
        threshold: float = 0.5,
        enforce: bool = False,
    ) -> None:
        super().__init__(app)
        self.detector = detector
        self.parser = parser
        self.metrics = metrics
        self.threshold = threshold
        self.enforce = enforce

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        if request.url.path in _SKIP_PATHS:
            return await call_next(request)

        body_bytes = await request.body()
        body_text = body_bytes.decode("utf-8", errors="replace")
        raw_req = RawHttpRequest(
            method=request.method,
            path=request.url.path,
            query=request.url.query,
            headers=dict(request.headers),
            body=body_text,
        )
        parsed = self.parser.parse(raw_req)
        pred = self.detector.predict(parsed, threshold=self.threshold, include_explanation=False)
        self.metrics.record(pred.verdict, pred.attack_family, pred.latency_ms)

        if self.enforce and pred.verdict == "block":
            return JSONResponse(
                status_code=403,
                content={
                    "detail": "Request blocked by WAFBench middleware",
                    "verdict": pred.verdict,
                    "attack_family": pred.attack_family,
                    "risk_score": pred.risk_score,
                    "latency_ms": pred.latency_ms,
                },
                headers={
                    "X-WAFBench-Verdict": pred.verdict,
                    "X-WAFBench-Family": pred.attack_family,
                    "X-WAFBench-Risk": f"{pred.risk_score:.4f}",
                    "X-WAFBench-Latency-Ms": f"{pred.latency_ms:.3f}",
                },
            )

        response = await call_next(request)
        response.headers["X-WAFBench-Verdict"] = pred.verdict
        response.headers["X-WAFBench-Family"] = pred.attack_family
        response.headers["X-WAFBench-Risk"] = f"{pred.risk_score:.4f}"
        response.headers["X-WAFBench-Latency-Ms"] = f"{pred.latency_ms:.3f}"
        return response
