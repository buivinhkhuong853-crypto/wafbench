"""Thread-safe live telemetry counters and JSONL audit log writer."""

from __future__ import annotations

import threading
import time
from collections import Counter, deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class WafAuditRecord(BaseModel):
    """Structured audit log entry emitted for every inspected request."""

    request_id: str
    timestamp: str
    method: str
    path: str
    mode: str
    verdict: str
    attack_family: str
    risk_score: float
    latency_ms: float
    escalated: bool = False
    model_name: str = ""
    anomalies: list[str] = Field(default_factory=list)


class WafTelemetryStore:
    """In-memory telemetry aggregator with optional JSONL audit persistence."""

    def __init__(
        self,
        *,
        audit_log_path: str | Path | None = None,
        max_recent: int = 100,
    ) -> None:
        self._lock = threading.Lock()
        self.audit_log_path = Path(audit_log_path) if audit_log_path is not None else None
        self._total = 0
        self._allowed = 0
        self._blocked = 0
        self._escalated = 0
        self._family_counts: Counter[str] = Counter()
        self._timestamps: deque[float] = deque()
        self._recent: deque[WafAuditRecord] = deque(maxlen=max_recent)

    def record(
        self,
        *,
        request_id: str,
        method: str,
        path: str,
        mode: str,
        verdict: str,
        attack_family: str,
        risk_score: float,
        latency_ms: float,
        escalated: bool = False,
        model_name: str = "",
        anomalies: list[str] | None = None,
    ) -> WafAuditRecord:
        """Record an inspection event and append it to the JSONL audit log."""
        now = time.monotonic()
        entry = WafAuditRecord(
            request_id=request_id,
            timestamp=datetime.now(UTC).isoformat(),
            method=method,
            path=path,
            mode=mode,
            verdict=verdict,
            attack_family=attack_family,
            risk_score=round(risk_score, 6),
            latency_ms=round(latency_ms, 4),
            escalated=escalated,
            model_name=model_name,
            anomalies=list(anomalies or []),
        )
        with self._lock:
            self._total += 1
            if verdict == "block":
                self._blocked += 1
            else:
                self._allowed += 1
            if escalated:
                self._escalated += 1
            self._family_counts[attack_family] += 1
            self._timestamps.append(now)
            cutoff = now - 60.0
            while self._timestamps and self._timestamps[0] < cutoff:
                self._timestamps.popleft()
            self._recent.appendleft(entry)

            if self.audit_log_path is not None:
                self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.audit_log_path.open("a", encoding="utf-8") as handle:
                    handle.write(entry.model_dump_json() + "\n")
        return entry

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable telemetry snapshot for the UI dashboard."""
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            while self._timestamps and self._timestamps[0] < cutoff:
                self._timestamps.popleft()
            rps = len(self._timestamps) / 60.0
            esc_rate = (self._escalated / self._total) if self._total > 0 else 0.0
            return {
                "total": self._total,
                "allowed": self._allowed,
                "blocked": self._blocked,
                "escalated": self._escalated,
                "escalation_rate": round(esc_rate, 4),
                "rps_60s": round(rps, 3),
                "family_counts": dict(self._family_counts),
                "audit_log_path": str(self.audit_log_path) if self.audit_log_path else None,
                "recent": [r.model_dump() for r in self._recent],
            }
