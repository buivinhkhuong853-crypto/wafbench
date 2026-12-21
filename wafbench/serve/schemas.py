"""Pydantic request and response schemas for the WAFBench inference API."""

from __future__ import annotations

from pydantic import BaseModel, Field

from wafbench.types import RawHttpRequest, Verdict


class ScoreRequest(BaseModel):
    """Input payload accepting either raw wire HTTP text or structured fields."""

    raw_http: str | None = None
    request: RawHttpRequest | None = None
    explain: bool = True
    top_k: int = Field(default=5, ge=1, le=20)
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)


class BatchScoreRequest(BaseModel):
    """Batch scoring request."""

    items: list[ScoreRequest] = Field(..., min_length=1, max_length=256)
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)


class TokenHighlightSchema(BaseModel):
    """Serialized character/token attribution span."""

    start: int
    end: int
    text: str
    weight: float
    reason: str


class ScoreResponse(BaseModel):
    """Structured inference response returned by ``POST /v1/score``."""

    verdict: Verdict
    attack_family: str
    risk_score: float
    class_probabilities: dict[str, float]
    latency_ms: float
    model_name: str
    anomalies: list[str] = Field(default_factory=list)
    highlights: list[TokenHighlightSchema] = Field(default_factory=list)


class BatchScoreResponse(BaseModel):
    """Batch inference response returned by ``POST /v1/batch``."""

    results: list[ScoreResponse]
    total_latency_ms: float
    count: int


class HealthResponse(BaseModel):
    """Service liveness and model metadata returned by ``GET /health``."""

    status: str
    model_name: str
    model_type: str
    device: str
    threshold: float
    enforce_mode: bool
    parameter_count: int
    footprint_mb: float


class ModelInfoSchema(BaseModel):
    """Metadata describing a model loaded inside the inference server."""

    name: str
    model_type: str
    device: str
    threshold: float
    parameter_count: int
    footprint_mb: float


class MutateRequest(BaseModel):
    """Live obfuscation mutation request for the interactive playground."""

    raw_http: str
    level: int = Field(default=3, ge=0, le=3)
    family: str = "default"
    seed: int = 42


class MutateResponse(BaseModel):
    """Mutated HTTP request returned by ``POST /v1/mutate``."""

    original_raw_http: str
    mutated_raw_http: str
    level: int
    family: str
    transforms: list[str] = Field(default_factory=list)


class CompareRequest(BaseModel):
    """Side-by-side multi-model scoring request for the playground."""

    raw_http: str
    deep_canonicalize: bool = False
    explain: bool = True
    explain_method: str = "auto"  # auto | occlusion | native
    top_k: int = Field(default=5, ge=1, le=12)


class RedTeamRunRequest(BaseModel):
    """Interactive adaptive red-team search request."""

    raw_http: str
    target_model: str
    family: str = "default"
    max_queries: int = Field(default=40, ge=1, le=100)
    max_depth: int = Field(default=4, ge=1, le=6)
    deep_canonicalize: bool = False
    seed: int = 42


class CompareModelResult(BaseModel):
    """Single detector result inside ``CompareResponse``."""

    model_name: str
    model_type: str
    verdict: Verdict
    attack_family: str
    risk_score: float
    threshold: float
    latency_ms: float
    class_probabilities: dict[str, float]
    highlights: list[TokenHighlightSchema] = Field(default_factory=list)


class CompareResponse(BaseModel):
    """Multi-model comparison payload including canonicalization diff."""

    edge_canonical: str
    deep_canonical: str
    anomalies: list[str] = Field(default_factory=list)
    deep_canonicalize_used: bool
    total_latency_ms: float
    results: list[CompareModelResult]
