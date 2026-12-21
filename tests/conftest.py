"""Shared pytest fixtures for WAFBench test suite."""

from __future__ import annotations

import pytest

from wafbench.data import generate_benchmark_corpus
from wafbench.obfuscation import ObfuscationPipeline
from wafbench.parsing import HttpRequestParser
from wafbench.types import ParsedHttpRequest, Sample


@pytest.fixture(scope="session")
def parser() -> HttpRequestParser:
    return HttpRequestParser(max_length=4096, deep_canonicalize=False)


@pytest.fixture(scope="session")
def deep_parser() -> HttpRequestParser:
    return HttpRequestParser(max_length=4096, deep_canonicalize=True)


@pytest.fixture(scope="session")
def pipeline() -> ObfuscationPipeline:
    return ObfuscationPipeline()


@pytest.fixture(scope="session")
def small_corpus() -> dict[str, list[Sample]]:
    return generate_benchmark_corpus(
        train_size=180,
        val_size=60,
        test_size=120,
        seed=123,
        benign_ratio_train=0.5,
        benign_ratio_val=0.5,
        benign_ratio_test=0.5,
    )


@pytest.fixture(scope="session")
def small_parsed_train(
    small_corpus: dict[str, list[Sample]],
    parser: HttpRequestParser,
) -> tuple[list[ParsedHttpRequest], list[int]]:
    items = small_corpus["train"]
    return [parser.parse(s.request) for s in items], [s.label_id for s in items]


@pytest.fixture(scope="session")
def small_parsed_val(
    small_corpus: dict[str, list[Sample]],
    parser: HttpRequestParser,
) -> tuple[list[ParsedHttpRequest], list[int]]:
    items = small_corpus["val"]
    return [parser.parse(s.request) for s in items], [s.label_id for s in items]
