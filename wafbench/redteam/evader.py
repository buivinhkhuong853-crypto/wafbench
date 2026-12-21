"""Query-budgeted black-box beam search evader over deterministic transforms."""

from __future__ import annotations

from collections.abc import Sequence

from wafbench.models.base import BaseDetector
from wafbench.obfuscation import TRANSFORM_REGISTRY, ObfuscationLevel, ObfuscationPipeline
from wafbench.parsing import HttpRequestParser, canonicalize_text
from wafbench.types import EvasionResult, RawHttpRequest, Sample

# Curated transform pool ordered from mild structural perturbations to heavy encoding.
DEFAULT_SEARCH_TRANSFORMS: tuple[str, ...] = (
    "case_randomize",
    "comment_split",
    "whitespace_sub",
    "html_entity_encode",
    "url_encode",
    "hex_charcode",
    "null_byte_insert",
    "unicode_fullwidth",
    "triple_url_encode",
)


class AdaptiveEvader:
    """Deterministic black-box beam search over composable obfuscation transforms.

    Runs strictly in-process against local ``BaseDetector`` instances on inert
    synthetic fixtures, enforcing a hard query budget ``max_queries`` and max
    composition depth ``max_depth``.
    """

    def __init__(
        self,
        *,
        max_queries: int = 40,
        max_depth: int = 4,
        beam_width: int = 4,
        deep_canonicalize: bool = False,
        seed: int = 42,
        transforms: Sequence[str] = DEFAULT_SEARCH_TRANSFORMS,
    ) -> None:
        for tname in transforms:
            if tname not in TRANSFORM_REGISTRY:
                raise ValueError(f"Unknown redteam transform '{tname}'.")
        self.max_queries = max(1, int(max_queries))
        self.max_depth = max(1, int(max_depth))
        self.beam_width = max(1, int(beam_width))
        self.deep_canonicalize = deep_canonicalize
        self.seed = seed
        self.transforms = tuple(transforms)
        self.pipeline = ObfuscationPipeline()
        self.parser = HttpRequestParser(deep_canonicalize=deep_canonicalize)

    def _score_request(self, detector: BaseDetector, req: RawHttpRequest) -> float:
        parsed = self.parser.parse(req)
        proba = detector.predict_proba([parsed])[0]
        return float(1.0 - proba[0])

    @staticmethod
    def _preserves_syntax(orig_req: RawHttpRequest, mut_req: RawHttpRequest) -> bool:
        """Ensure mutation did not wipe payload-bearing query/body content."""
        if orig_req.query:
            orig_c = canonicalize_text(orig_req.query, deep=True).text.strip()
            mut_c = canonicalize_text(mut_req.query, deep=True).text.strip()
            if orig_c and not mut_c:
                return False
        if orig_req.body:
            orig_b = canonicalize_text(orig_req.body, deep=True).text.strip()
            mut_b = canonicalize_text(mut_req.body, deep=True).text.strip()
            if orig_b and not mut_b:
                return False
        return True

    def evade_sample(
        self,
        detector: BaseDetector,
        sample: Sample,
        *,
        threshold: float | None = None,
    ) -> EvasionResult:
        """Attempt to evade ``detector`` on an inert ``Sample`` within query budget."""
        eff_thr = detector.calibrated_threshold if threshold is None else threshold
        return self._search(
            detector=detector,
            req=sample.request,
            sample_id=sample.sample_id,
            family=sample.label,
            threshold=eff_thr,
        )

    def evade_raw_http(
        self,
        detector: BaseDetector,
        raw_http: str,
        *,
        family: str = "default",
        threshold: float | None = None,
    ) -> EvasionResult:
        """Run adaptive evasion on a raw HTTP request string (for Playground API)."""
        parsed = self.parser.parse(raw_http)
        req = RawHttpRequest(
            method=parsed.method,
            path=parsed.path,
            query=parsed.raw_query,
            http_version=parsed.http_version,
            headers=parsed.headers,
            body=parsed.body,
        )
        eff_thr = detector.calibrated_threshold if threshold is None else threshold
        return self._search(
            detector=detector,
            req=req,
            sample_id="live_playground",
            family=family,
            threshold=eff_thr,
        )

    def _search(
        self,
        *,
        detector: BaseDetector,
        req: RawHttpRequest,
        sample_id: str,
        family: str,
        threshold: float,
    ) -> EvasionResult:
        orig_wire = req.to_wire_text()
        init_risk = self._score_request(detector, req)
        queries = 1

        if init_risk < threshold:
            return EvasionResult(
                sample_id=sample_id,
                family=family,
                initial_risk=round(init_risk, 6),
                final_risk=round(init_risk, 6),
                threshold=round(threshold, 6),
                initially_blocked=False,
                evaded=False,
                queries_used=queries,
                depth=0,
                transform_chain=[],
                original_raw_http=orig_wire,
                evaded_raw_http=orig_wire,
            )

        # Beam entries: (risk, req, chain)
        best = (init_risk, req, list[str]())
        beam: list[tuple[float, RawHttpRequest, list[str]]] = [best]
        seen_wires: set[str] = {orig_wire}

        for depth in range(1, self.max_depth + 1):
            if queries >= self.max_queries or best[0] < threshold:
                break
            next_candidates: list[tuple[float, RawHttpRequest, list[str]]] = []

            for _score, cur_req, cur_chain in beam:
                for t_idx, tname in enumerate(self.transforms):
                    if queries >= self.max_queries:
                        break
                    # Avoid repeating identical transform consecutively.
                    if cur_chain and cur_chain[-1] == tname:
                        continue
                    local_seed = self.seed + depth * 101 + t_idx * 37 + queries * 13
                    mut_req, applied = self.pipeline.mutate_request(
                        cur_req,
                        level=ObfuscationLevel.L1,
                        seed=local_seed,
                        family=family,
                        transforms=[tname],
                    )
                    wire = mut_req.to_wire_text()
                    if wire in seen_wires or not self._preserves_syntax(req, mut_req):
                        continue
                    seen_wires.add(wire)

                    risk = self._score_request(detector, mut_req)
                    queries += 1
                    new_chain = cur_chain + applied
                    cand = (risk, mut_req, new_chain)
                    next_candidates.append(cand)
                    if risk < best[0]:
                        best = cand
                    if risk < threshold:
                        return EvasionResult(
                            sample_id=sample_id,
                            family=family,
                            initial_risk=round(init_risk, 6),
                            final_risk=round(risk, 6),
                            threshold=round(threshold, 6),
                            initially_blocked=True,
                            evaded=True,
                            queries_used=queries,
                            depth=len(new_chain),
                            transform_chain=new_chain,
                            original_raw_http=orig_wire,
                            evaded_raw_http=wire,
                        )
                if queries >= self.max_queries:
                    break

            if not next_candidates:
                break
            next_candidates.sort(key=lambda item: item[0])
            beam = next_candidates[: self.beam_width]

        return EvasionResult(
            sample_id=sample_id,
            family=family,
            initial_risk=round(init_risk, 6),
            final_risk=round(best[0], 6),
            threshold=round(threshold, 6),
            initially_blocked=True,
            evaded=best[0] < threshold,
            queries_used=queries,
            depth=len(best[2]),
            transform_chain=best[2],
            original_raw_http=orig_wire,
            evaded_raw_http=best[1].to_wire_text(),
        )
