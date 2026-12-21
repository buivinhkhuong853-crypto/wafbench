"""Lightweight inert echo upstream server for local reverse-proxy demos."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request

app = FastAPI(title="WAFBench Inert Echo Upstream", version="3.0.0")


@app.api_route(
    "/{full_path:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"],
)
async def echo(request: Request, full_path: str) -> dict[str, Any]:
    """Echo metadata of inbound requests without executing any payload."""
    body_bytes = await request.body()
    return {
        "upstream": "wafbench-echo",
        "method": request.method,
        "path": f"/{full_path}",
        "query": request.url.query,
        "body_length": len(body_bytes),
    }
