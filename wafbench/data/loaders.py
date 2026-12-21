"""Adapters for public HTTP anomaly datasets (CSIC-2010, HTTPParams CSV, JSONL)."""

from __future__ import annotations

import csv
import json
import urllib.parse
from collections.abc import Sequence
from pathlib import Path

from wafbench.parsing import HttpRequestParser
from wafbench.types import CLASSES, LABEL_TO_ID, RawHttpRequest, Sample, SplitName

_ATTACK_ALIASES: dict[str, str] = {
    "normal": "benign",
    "benign": "benign",
    "valid": "benign",
    "ham": "benign",
    "0": "benign",
    "sqli": "sqli",
    "sql": "sqli",
    "sql_injection": "sqli",
    "sql injection": "sqli",
    "xss": "xss",
    "cross_site_scripting": "xss",
    "ssrf": "ssrf",
    "path_traversal": "path_traversal",
    "path-traversal": "path_traversal",
    "traversal": "path_traversal",
    "lfi": "path_traversal",
    "cmdi": "cmdi",
    "cmd": "cmdi",
    "command_injection": "cmdi",
    "command-injection": "cmdi",
    "rce": "cmdi",
    "1": "sqli",
    "anom": "sqli",
    "anomalous": "sqli",
}


def _normalize_label(raw_label: str) -> str:
    cleaned = raw_label.strip().lower()
    mapped = _ATTACK_ALIASES.get(cleaned, cleaned)
    if mapped not in CLASSES:
        return "sqli" if cleaned not in ("", "0", "normal", "benign") else "benign"
    return mapped


class CSIC2010Loader:
    """Loader for CSIC-2010 raw HTTP request text files.

    Expects blocks of raw HTTP/1.1 requests separated by one or more blank lines.
    """

    def __init__(self, parser: HttpRequestParser | None = None) -> None:
        self.parser = parser or HttpRequestParser()

    def load_file(
        self,
        path: str | Path,
        label: str = "benign",
        split: SplitName = "test",
        max_samples: int | None = None,
    ) -> list[Sample]:
        """Parse a CSIC-2010 text dump into ``Sample`` instances."""
        file_path = Path(path)
        content = file_path.read_text(encoding="utf-8", errors="replace")
        norm_label = _normalize_label(label)
        label_id = LABEL_TO_ID[norm_label]

        blocks = self._split_requests(content)
        if max_samples is not None:
            blocks = blocks[:max_samples]

        samples: list[Sample] = []
        for idx, block in enumerate(blocks):
            parsed = self.parser.parse(block)
            req = RawHttpRequest(
                method=parsed.method,
                path=parsed.path,
                query=parsed.raw_query,
                http_version=parsed.http_version,
                headers=parsed.headers,
                body=parsed.body,
            )
            samples.append(
                Sample(
                    sample_id=f"csic_{split}_{norm_label}_{idx}",
                    request=req,
                    label=norm_label,
                    label_id=label_id,
                    template_id=f"csic2010_{file_path.stem}_{idx}",
                    split=split,
                    source="csic2010",
                )
            )
        return samples

    @staticmethod
    def _split_requests(content: str) -> list[str]:
        normalized = content.replace("\r\n", "\n").strip()
        if not normalized:
            return []
        lines = normalized.split("\n")
        blocks: list[str] = []
        current: list[str] = []
        blank_streak = 0
        for line in lines:
            if line.strip() == "":
                blank_streak += 1
                if blank_streak >= 2 and current:
                    blocks.append("\n".join(current))
                    current = []
                    blank_streak = 0
                elif current:
                    current.append(line)
            else:
                if (
                    blank_streak == 1
                    and current
                    and line.startswith(("GET ", "POST ", "PUT ", "DELETE ", "HEAD ", "OPTIONS "))
                ):
                    blocks.append("\n".join(current))
                    current = [line]
                else:
                    current.append(line)
                blank_streak = 0
        if current:
            blocks.append("\n".join(current))
        return blocks


class HttpParamsCsvLoader:
    """Loader for HTTPParams-style CSV files (``payload``, ``attack_type``, ``label``)."""

    def __init__(
        self,
        payload_col: str = "payload",
        label_col: str = "attack_type",
        fallback_label_col: str = "label",
        default_path: str = "/api/v1/search",
        default_param: str = "q",
    ) -> None:
        self.payload_col = payload_col
        self.label_col = label_col
        self.fallback_label_col = fallback_label_col
        self.default_path = default_path
        self.default_param = default_param

    def load_file(
        self,
        path: str | Path,
        split: SplitName = "test",
        max_samples: int | None = None,
    ) -> list[Sample]:
        """Load CSV rows and wrap each payload inside a ``RawHttpRequest``."""
        file_path = Path(path)
        samples: list[Sample] = []
        with file_path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            reader = csv.DictReader(handle)
            for idx, row in enumerate(reader):
                if max_samples is not None and idx >= max_samples:
                    break
                payload = (row.get(self.payload_col) or "").strip()
                raw_label = row.get(self.label_col) or row.get(self.fallback_label_col) or "benign"
                norm_label = _normalize_label(raw_label)
                query = f"{self.default_param}={urllib.parse.quote_plus(payload)}"
                req = RawHttpRequest(
                    method="GET",
                    path=self.default_path,
                    query=query,
                    headers={"Host": "bench.example.invalid", "Accept": "application/json"},
                )
                samples.append(
                    Sample(
                        sample_id=f"httpparams_{split}_{idx}",
                        request=req,
                        label=norm_label,
                        label_id=LABEL_TO_ID[norm_label],
                        template_id=f"httpparams_{file_path.stem}_{idx}",
                        split=split,
                        source="httpparams_csv",
                    )
                )
        return samples


def save_jsonl(samples: Sequence[Sample], path: str | Path) -> None:
    """Serialize samples to a JSONL file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(sample.model_dump_json() + "\n")


def load_jsonl(path: str | Path) -> list[Sample]:
    """Load samples from a JSONL file."""
    in_path = Path(path)
    samples: list[Sample] = []
    with in_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            samples.append(Sample.model_validate(json.loads(stripped)))
    return samples


def load_corpus(data_dir: str | Path) -> dict[str, list[Sample]]:
    """Load ``train.jsonl``, ``val.jsonl``, and ``test.jsonl`` from a directory."""
    root = Path(data_dir)
    corpus: dict[str, list[Sample]] = {}
    for split in ("train", "val", "test"):
        split_path = root / f"{split}.jsonl"
        if split_path.exists():
            corpus[split] = load_jsonl(split_path)
    return corpus
