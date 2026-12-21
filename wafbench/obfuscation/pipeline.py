"""Composable multi-layer adversarial obfuscation pipeline (L0 -> L3)."""

from __future__ import annotations

import random
import urllib.parse
from collections.abc import Sequence
from enum import IntEnum

from wafbench.obfuscation.transforms import TRANSFORM_REGISTRY
from wafbench.types import RawHttpRequest


class ObfuscationLevel(IntEnum):
    """Severity levels for deterministic obfuscation pipelines."""

    L0 = 0  # Clean baseline (no mutation)
    L1 = 1  # Mild single-layer evasion
    L2 = 2  # Moderate two-layer evasion
    L3 = 3  # Heavy multi-layer evasion


_FAMILY_SCHEDULES: dict[str, dict[ObfuscationLevel, tuple[str, ...]]] = {
    "sqli": {
        ObfuscationLevel.L0: (),
        ObfuscationLevel.L1: ("case_randomize",),
        ObfuscationLevel.L2: ("comment_split", "url_encode"),
        ObfuscationLevel.L3: (
            "comment_split",
            "whitespace_sub",
            "unicode_fullwidth",
            "triple_url_encode",
        ),
    },
    "xss": {
        ObfuscationLevel.L0: (),
        ObfuscationLevel.L1: ("case_randomize",),
        ObfuscationLevel.L2: ("html_entity_encode", "case_randomize"),
        ObfuscationLevel.L3: (
            "comment_split",
            "html_entity_encode",
            "unicode_fullwidth",
            "null_byte_insert",
        ),
    },
    "ssrf": {
        ObfuscationLevel.L0: (),
        ObfuscationLevel.L1: ("case_randomize",),
        ObfuscationLevel.L2: ("hex_charcode", "url_encode"),
        ObfuscationLevel.L3: (
            "unicode_fullwidth",
            "null_byte_insert",
            "triple_url_encode",
        ),
    },
    "path_traversal": {
        ObfuscationLevel.L0: (),
        ObfuscationLevel.L1: ("hex_charcode",),
        ObfuscationLevel.L2: ("null_byte_insert", "url_encode"),
        ObfuscationLevel.L3: (
            "unicode_fullwidth",
            "null_byte_insert",
            "triple_url_encode",
        ),
    },
    "cmdi": {
        ObfuscationLevel.L0: (),
        ObfuscationLevel.L1: ("whitespace_sub",),
        ObfuscationLevel.L2: ("comment_split", "hex_charcode"),
        ObfuscationLevel.L3: (
            "comment_split",
            "whitespace_sub",
            "unicode_fullwidth",
            "null_byte_insert",
            "url_encode",
        ),
    },
    "default": {
        ObfuscationLevel.L0: (),
        ObfuscationLevel.L1: ("case_randomize",),
        ObfuscationLevel.L2: ("whitespace_sub", "url_encode"),
        ObfuscationLevel.L3: (
            "comment_split",
            "unicode_fullwidth",
            "null_byte_insert",
            "triple_url_encode",
        ),
    },
}


class ObfuscationPipeline:
    """Applies deterministic, composable mutation schedules to payloads and HTTP requests."""

    def get_schedule(self, level: ObfuscationLevel, family: str | None = None) -> tuple[str, ...]:
        """Return the ordered tuple of transform names for a severity level and family."""
        key = family if family in _FAMILY_SCHEDULES else "default"
        return _FAMILY_SCHEDULES[key][ObfuscationLevel(level)]

    def mutate_text(
        self,
        text: str,
        level: ObfuscationLevel = ObfuscationLevel.L0,
        seed: int = 42,
        family: str | None = None,
        transforms: Sequence[str] | None = None,
    ) -> tuple[str, list[str]]:
        """Apply obfuscation transforms to a raw text payload deterministically."""
        rng = random.Random(seed)
        selected = (
            list(transforms)
            if transforms is not None
            else list(self.get_schedule(ObfuscationLevel(level), family))
        )

        if not selected:
            return text, []

        current = text
        applied: list[str] = []
        for name in selected:
            fn = TRANSFORM_REGISTRY.get(name)
            if fn is None:
                raise ValueError(
                    f"Unknown transform '{name}'. Available: {sorted(TRANSFORM_REGISTRY)}"
                )
            current = fn(current, rng)
            applied.append(name)
        return current, applied

    def mutate_request(
        self,
        req: RawHttpRequest,
        level: ObfuscationLevel = ObfuscationLevel.L0,
        seed: int = 42,
        family: str | None = None,
        transforms: Sequence[str] | None = None,
    ) -> tuple[RawHttpRequest, list[str]]:
        """Mutate payload-bearing fields of an HTTP request while preserving framing."""
        lvl = ObfuscationLevel(level)
        if lvl == ObfuscationLevel.L0 and not transforms:
            return req.model_copy(deep=True), []

        mutated = req.model_copy(deep=True)
        applied_all: list[str] = []
        local_seed = seed

        # Mutate query parameter values if query string is present.
        if mutated.query:
            pairs = urllib.parse.parse_qsl(mutated.query, keep_blank_values=True)
            if pairs:
                new_pairs: list[tuple[str, str]] = []
                for idx, (k, v) in enumerate(pairs):
                    if v:
                        mv, applied = self.mutate_text(
                            v,
                            level=lvl,
                            seed=local_seed + idx * 17,
                            family=family,
                            transforms=transforms,
                        )
                        new_pairs.append((k, mv))
                        applied_all = applied_all or applied
                    else:
                        new_pairs.append((k, v))
                # Preserve mutated encodings verbatim while keeping HTTP/1.1 request-line valid.
                safe_pairs = [
                    (
                        k,
                        v.replace("\r", "%0d").replace("\n", "%0a").replace("\t", "%09"),
                    )
                    for k, v in new_pairs
                ]
                mutated.query = "&".join(f"{k}={v}" for k, v in safe_pairs)
            else:
                mutated.query, applied = self.mutate_text(
                    mutated.query,
                    level=lvl,
                    seed=local_seed,
                    family=family,
                    transforms=transforms,
                )
                applied_all = applied_all or applied

        # Mutate body if present.
        if mutated.body:
            mutated.body, applied = self.mutate_text(
                mutated.body,
                level=lvl,
                seed=local_seed + 101,
                family=family,
                transforms=transforms,
            )
            applied_all = applied_all or applied

        # If neither query nor body carried content, mutate sensitive headers or path.
        if not mutated.query and not mutated.body:
            target_header = None
            for candidate in ("referer", "user-agent", "x-forwarded-host", "cookie"):
                for actual in mutated.headers:
                    if actual.lower() == candidate:
                        target_header = actual
                        break
                if target_header is not None:
                    break

            if target_header is not None:
                mutated.headers[target_header], applied = self.mutate_text(
                    mutated.headers[target_header],
                    level=lvl,
                    seed=local_seed + 211,
                    family=family,
                    transforms=transforms,
                )
                applied_all = applied_all or applied
            elif mutated.path and mutated.path != "/":
                prefix, _, tail = mutated.path.partition("/")
                mutated_tail, applied = self.mutate_text(
                    tail,
                    level=lvl,
                    seed=local_seed + 307,
                    family=family,
                    transforms=transforms,
                )
                mutated.path = f"{prefix}/{mutated_tail}"
                applied_all = applied_all or applied

        return mutated, applied_all
