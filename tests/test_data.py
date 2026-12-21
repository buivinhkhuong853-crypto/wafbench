"""Tests for public dataset adapters and zero-leakage corpus generation."""

from __future__ import annotations

from pathlib import Path

import pytest

from wafbench.data import (
    CSIC2010Loader,
    HttpParamsCsvLoader,
    assert_zero_template_leakage,
    generate_benchmark_corpus,
    load_jsonl,
    save_jsonl,
)
from wafbench.types import CLASSES, Sample


def test_generated_corpus_has_zero_leakage(small_corpus: dict[str, list[Sample]]) -> None:
    assert_zero_template_leakage(
        small_corpus["train"],
        small_corpus["val"],
        small_corpus["test"],
    )
    for split, items in small_corpus.items():
        present = {s.label for s in items}
        assert present == set(CLASSES), f"Missing classes in {split}: {set(CLASSES) - present}"


def test_leakage_assertion_detects_template_overlap(small_corpus: dict[str, list[Sample]]) -> None:
    leaked_test = list(small_corpus["test"])
    leaked_sample = small_corpus["train"][0].model_copy(update={"split": "test"})
    leaked_test.append(leaked_sample)
    with pytest.raises(ValueError, match="leakage"):
        assert_zero_template_leakage(small_corpus["train"], small_corpus["val"], leaked_test)


def test_jsonl_round_trip(small_corpus: dict[str, list[Sample]], tmp_path: Path) -> None:
    out_file = tmp_path / "train.jsonl"
    save_jsonl(small_corpus["train"], out_file)
    loaded = load_jsonl(out_file)
    assert len(loaded) == len(small_corpus["train"])
    assert loaded[0].sample_id == small_corpus["train"][0].sample_id
    assert loaded[0].request == small_corpus["train"][0].request


def test_csic2010_loader_parses_blocks(tmp_path: Path) -> None:
    dump = tmp_path / "normal.txt"
    dump.write_text(
        "GET /app/home?id=1 HTTP/1.1\nHost: demo.invalid\n\n\n"
        "POST /app/login HTTP/1.1\nHost: demo.invalid\n"
        "Content-Type: application/x-www-form-urlencoded\n\nuser=alice\n",
        encoding="utf-8",
    )
    loader = CSIC2010Loader()
    samples = loader.load_file(dump, label="normal", split="test")
    assert len(samples) == 2
    assert samples[0].label == "benign"
    assert samples[1].request.method == "POST"
    assert samples[1].source == "csic2010"


def test_httpparams_csv_loader(tmp_path: Path) -> None:
    csv_path = tmp_path / "params.csv"
    csv_path.write_text(
        "payload,attack_type,label\n"
        "hello world,normal,0\n"
        "1' OR 1=1 --,sqli,1\n"
        "<script>noop(1)</script>,xss,1\n",
        encoding="utf-8",
    )
    loader = HttpParamsCsvLoader()
    samples = loader.load_file(csv_path, split="test")
    assert len(samples) == 3
    assert [s.label for s in samples] == ["benign", "sqli", "xss"]
    assert samples[0].source == "httpparams_csv"


def test_generator_stratified_benign_ratio() -> None:
    corpus = generate_benchmark_corpus(
        train_size=200,
        val_size=100,
        test_size=200,
        seed=7,
        benign_ratio_test=0.6,
    )
    benign_test = sum(1 for s in corpus["test"] if s.label == "benign")
    assert benign_test == 120
