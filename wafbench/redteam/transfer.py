"""Cross-model Attack Success Rate (ASR) and transferability benchmark."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from wafbench.models.base import BaseDetector
from wafbench.parsing import HttpRequestParser
from wafbench.redteam.evader import AdaptiveEvader
from wafbench.types import (
    ATTACK_CLASSES,
    EvasionResult,
    RedTeamSummary,
    Sample,
    TransferMatrixReport,
)


def _select_stratified_attacks(
    test_samples: Sequence[Sample],
    samples_per_family: int,
) -> list[Sample]:
    by_family: dict[str, list[Sample]] = {f: [] for f in ATTACK_CLASSES}
    for s in test_samples:
        if s.label in by_family and len(by_family[s.label]) < samples_per_family:
            by_family[s.label].append(s)
    selected: list[Sample] = []
    for f in ATTACK_CLASSES:
        selected.extend(by_family[f])
    return selected


def run_transfer_benchmark(
    detectors: Sequence[BaseDetector],
    test_samples: Sequence[Sample],
    *,
    max_queries: int = 40,
    max_depth: int = 4,
    beam_width: int = 4,
    samples_per_family: int = 8,
    seed: int = 42,
) -> TransferMatrixReport:
    """Craft adaptive evasions per model and measure raw vs canonicalized transfer."""
    selected = _select_stratified_attacks(test_samples, samples_per_family)
    if not selected or not detectors:
        return TransferMatrixReport(
            models=[d.name for d in detectors],
            budget=max_queries,
            max_depth=max_depth,
            samples_per_model=len(selected),
            per_model_asr={},
            raw_transfer_matrix=[],
            canonicalized_transfer_matrix=[],
        )

    evader = AdaptiveEvader(
        max_queries=max_queries,
        max_depth=max_depth,
        beam_width=beam_width,
        deep_canonicalize=False,
        seed=seed,
    )
    raw_parser = HttpRequestParser(deep_canonicalize=False)
    deep_parser = HttpRequestParser(deep_canonicalize=True)

    names = [d.name for d in detectors]
    per_model_asr: dict[str, RedTeamSummary] = {}
    evaded_by_source: dict[str, list[EvasionResult]] = {}

    for src in detectors:
        results = [evader.evade_sample(src, s) for s in selected]
        blocked = [r for r in results if r.initially_blocked]
        evaded = [r for r in blocked if r.evaded]
        asr = (len(evaded) / len(blocked)) if blocked else 0.0
        mean_q = float(np.mean([r.queries_used for r in blocked])) if blocked else 0.0
        mean_d = float(np.mean([r.depth for r in evaded])) if evaded else 0.0
        per_model_asr[src.name] = RedTeamSummary(
            target_name=src.name,
            samples_tested=len(selected),
            initially_blocked=len(blocked),
            evaded_count=len(evaded),
            asr=round(asr, 6),
            mean_queries=round(mean_q, 2),
            mean_depth=round(mean_d, 2),
        )
        # If no sample evaded source, evaluate all blocked attempts' best mutations
        # so the transfer matrix reflects actual adversarial pressure.
        evaded_by_source[src.name] = evaded if evaded else blocked

    n = len(detectors)
    raw_matrix = np.zeros((n, n), dtype=np.float64)
    canon_matrix = np.zeros((n, n), dtype=np.float64)

    for i, src in enumerate(detectors):
        payloads = evaded_by_source[src.name]
        if not payloads:
            continue
        raw_reqs = [raw_parser.parse(r.evaded_raw_http) for r in payloads]
        deep_reqs = [deep_parser.parse(r.evaded_raw_http) for r in payloads]
        for j, tgt in enumerate(detectors):
            thr = tgt.calibrated_threshold
            p_raw = tgt.predict_proba(raw_reqs)
            p_deep = tgt.predict_proba(deep_reqs)
            r_raw = 1.0 - p_raw[:, 0]
            r_deep = 1.0 - p_deep[:, 0]
            raw_matrix[i, j] = float(np.mean(r_raw < thr))
            canon_matrix[i, j] = float(np.mean(r_deep < thr))

    return TransferMatrixReport(
        models=names,
        budget=max_queries,
        max_depth=max_depth,
        samples_per_model=len(selected),
        per_model_asr=per_model_asr,
        raw_transfer_matrix=[[round(float(v), 4) for v in row] for row in raw_matrix.tolist()],
        canonicalized_transfer_matrix=[
            [round(float(v), 4) for v in row] for row in canon_matrix.tolist()
        ],
    )
