"""Model-agnostic sliding-window occlusion saliency explainability."""

from __future__ import annotations

import numpy as np

from wafbench.models.base import BaseDetector, merge_char_saliency
from wafbench.types import ParsedHttpRequest, TokenHighlight


def sliding_window_occlusion_saliency(
    detector: BaseDetector,
    request: ParsedHttpRequest,
    *,
    window_size: int = 12,
    stride: int = 6,
    top_k: int = 5,
    max_windows: int = 64,
) -> list[TokenHighlight]:
    """Compute character-level attribution by measuring risk drop under span masking."""
    text = request.canonical_text
    if not text:
        return []

    win = max(4, min(window_size, len(text)))
    step = max(2, stride)
    # Cover up to max_windows evenly if request is long.
    starts = list(range(0, max(1, len(text) - win + 1), step))
    if len(starts) > max_windows:
        pick = np.linspace(0, len(starts) - 1, max_windows, dtype=int)
        starts = [starts[i] for i in pick]

    variants: list[ParsedHttpRequest] = [request]
    spans: list[tuple[int, int]] = []
    for start in starts:
        end = min(len(text), start + win)
        masked_text = text[:start] + (" " * (end - start)) + text[end:]
        variants.append(request.model_copy(update={"canonical_text": masked_text}))
        spans.append((start, end))

    probas = detector.predict_proba(variants)
    base_risk = float(1.0 - probas[0, 0])
    if base_risk <= 0.01:
        return []

    char_scores = np.zeros(len(text), dtype=np.float64)
    char_counts = np.zeros(len(text), dtype=np.float64)
    for idx, (s, e) in enumerate(spans):
        occ_risk = float(1.0 - probas[idx + 1, 0])
        delta = max(0.0, base_risk - occ_risk)
        char_scores[s:e] += delta
        char_counts[s:e] += 1.0

    nonzero = char_counts > 0
    char_scores[nonzero] /= char_counts[nonzero]
    return merge_char_saliency(
        text,
        char_scores,
        top_k=top_k,
        min_len=3,
        reason="occlusion_saliency",
    )
