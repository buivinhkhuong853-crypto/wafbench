# Contributing to WAFBench

Thank you for helping improve WAFBench.

## Development Setup

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install -e ".[dev]"
```

## Verification Gates

Before opening a pull request, run all checks:

```bash
ruff check wafbench tests
ruff format --check wafbench tests
mypy wafbench
pytest -v
```

## Adding a New Detector

1. Implement a subclass of `BaseDetector` in `wafbench/models/`.
2. Implement `fit`, `predict_proba`, `explain`, `save`, `load`, `parameter_count`, and `footprint_mb`.
3. Register the new `model_type` in `wafbench/models/registry.py`.
4. Add a parametrized entry in `tests/test_models.py` to enforce the unified detector contract.

## Safety & Data Guidelines

- Never commit weaponized exploit payloads, real credentials, sensitive host paths, or private traffic captures.
- Built-in synthetic generators and test fixtures must use inert placeholders, RFC 5737 test-net IPs (`192.0.2.x`, `198.51.100.x`, `203.0.113.x`), and `.invalid` domains.
- Keep dataset splits strictly disjoint by `template_id` and exact wire request text.
