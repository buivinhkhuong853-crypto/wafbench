"""Tests for deterministic adversarial obfuscation transforms and invariants."""

from __future__ import annotations

import random

import pytest

from wafbench.obfuscation import TRANSFORM_REGISTRY, ObfuscationLevel, ObfuscationPipeline
from wafbench.parsing import HttpRequestParser, canonicalize_text
from wafbench.types import RawHttpRequest


def test_deterministic_seeding(pipeline: ObfuscationPipeline) -> None:
    sample = "1' UNION SELECT bench_col FROM bench_tbl -- "
    m1, a1 = pipeline.mutate_text(sample, level=ObfuscationLevel.L3, seed=99, family="sqli")
    m2, a2 = pipeline.mutate_text(sample, level=ObfuscationLevel.L3, seed=99, family="sqli")
    m3, _ = pipeline.mutate_text(sample, level=ObfuscationLevel.L3, seed=100, family="sqli")
    assert m1 == m2
    assert a1 == a2
    assert m1 != m3


def test_all_registered_transforms_execute() -> None:
    payload = "<script>UNION SELECT bench_col FROM bench_tbl; ../sandbox_fixture/item.txt</script>"
    for name, fn in TRANSFORM_REGISTRY.items():
        out = fn(payload, random.Random(42))
        assert isinstance(out, str)
        assert len(out) > 0, f"Transform {name} returned empty string"


def test_severity_progression_increases_transforms(pipeline: ObfuscationPipeline) -> None:
    payload = "1' UNION SELECT bench_col FROM bench_tbl -- "
    counts = []
    for level in (
        ObfuscationLevel.L0,
        ObfuscationLevel.L1,
        ObfuscationLevel.L2,
        ObfuscationLevel.L3,
    ):
        mutated, applied = pipeline.mutate_text(payload, level=level, seed=42, family="sqli")
        if level == ObfuscationLevel.L0:
            assert mutated == payload
            assert applied == []
        else:
            assert len(applied) >= 1
        counts.append(len(applied))
    assert counts[0] < counts[1] < counts[2] < counts[3]


@pytest.mark.parametrize(
    ("transform_name", "payload", "expected_fragment"),
    [
        ("url_encode", "UNION SELECT bench_col", "UNION SELECT bench_col"),
        ("triple_url_encode", "../sandbox_fixture/item.txt", "../sandbox_fixture/item.txt"),
        ("unicode_fullwidth", "UNION SELECT bench_col", "UNION SELECT bench_col"),
        ("html_entity_encode", "<script>bench_mark(1)</script>", "<script>bench_mark(1)</script>"),
        ("whitespace_sub", "UNION SELECT bench_col", "UNION SELECT bench_col"),
        ("null_byte_insert", "../sandbox_fixture/item.txt", "../sandbox_fixture/item.txt"),
        ("comment_split", "UNION SELECT bench_col", "UNION SELECT bench_col"),
    ],
)
def test_deep_canonicalization_reversibility_invariant(
    transform_name: str,
    payload: str,
    expected_fragment: str,
) -> None:
    fn = TRANSFORM_REGISTRY[transform_name]
    obfuscated = fn(payload, random.Random(7))
    recovered = canonicalize_text(obfuscated, deep=True).text
    assert recovered.lower() == expected_fragment.lower()


def test_mutate_request_preserves_http_framing(
    pipeline: ObfuscationPipeline,
    parser: HttpRequestParser,
) -> None:
    req = RawHttpRequest(
        method="GET",
        path="/api/v1/search",
        query="q=1' UNION SELECT bench_col FROM bench_tbl -- ",
        headers={"Host": "app.example.invalid", "Accept": "application/json"},
    )
    mutated, applied = pipeline.mutate_request(
        req,
        level=ObfuscationLevel.L2,
        seed=42,
        family="sqli",
    )
    assert len(applied) >= 2
    assert mutated.method == "GET"
    assert mutated.path == "/api/v1/search"
    parsed = parser.parse(mutated.to_wire_text())
    assert parsed.method == "GET"
    assert parsed.path == "/api/v1/search"
    assert "multi_encoded" in parsed.anomalies


def test_unknown_transform_raises(pipeline: ObfuscationPipeline) -> None:
    with pytest.raises(ValueError, match="Unknown transform"):
        pipeline.mutate_text("abc", transforms=["does_not_exist"])
