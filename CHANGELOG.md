# Changelog

All notable changes to `wafbench` are documented in this file.

## [3.0.0] — 2026-12-21

### Added
- **Post-Hoc Probability Calibration** (`wafbench/eval/calibration.py`): `TemperatureScaler` (NLL-fitted on validation logits for neural models), monotonic `PlattCalibrator` (for rules and classical ML), Expected Calibration Error (ECE), Brier Score, and reliability diagrams (`reports/figures/reliability_diagrams.png`).
- **Two-Stage Hybrid Cascade WAF** (`wafbench/models/cascade.py`, `wafbench cascade`): Deep Canonicalizer + Platt-calibrated `tfidf_lgbm` fast gate escalating ambiguous requests inside `[tau_low, tau_high]` to ONNX-accelerated Temperature-scaled `char_cnn` (`4.6%` escalation rate on test traffic).
- **Black-Box Adaptive Red-Teamer** (`wafbench/redteam/`, `wafbench redteam`): Deterministic in-process beam search (`Q=40`, `D=4`) over composable evasion transforms against inert fixtures, plus raw vs. deep-canonicalized cross-model transferability heatmap (`reports/figures/evasion_transfer_matrix.png`).
- **Statistical Rigor & Occlusion Saliency** (`wafbench/eval/stats.py`, `wafbench/eval/explain.py`): Stratified bootstrap 95% confidence intervals (`B=1,000`), paired McNemar's exact binomial significance tests, and model-agnostic sliding-window occlusion saliency.
- **Reverse-Proxy WAF & 3-Tab UI** (`wafbench/serve/proxy.py`, `wafbench proxy`, `docker-compose.yml`): Fixed-origin HTTP reverse proxy supporting `block` (HTTP `403` JSON) and `shadow` modes, RFC 9110 hop-by-hop header stripping, JSONL audit logs, rolling telemetry, and upgraded dark-mode UI (`Playground`, `Adaptive Red-Teamer`, `Live Telemetry`).

### Measured Highlights
- `cascade_waf`: `0.9594` L0 Macro-F1, `0.9025` L3 Macro-F1, `0.9287` `R@0.1% FPR`, `4.6%` escalation rate, `47.2%` adaptive red-team ASR (`29.1` mean queries vs. `100.0%` / `4.3` queries on standalone `tfidf_lgbm`).
- `char_cnn` Temperature Scaling (`T=0.45`): ECE `0.1631 → 0.0314` (`5.2×` lower), L0 Macro-F1 `0.9121`.
- `rules` Platt Calibration: ECE `0.2496 → 0.0119` (`21×` lower).
- `tiny_transformer` regularized schedule: `R@0.1% FPR` `0.0862 → 0.3950` (`4.6×` higher vs. v2.0).

## [2.0.0] — 2026-12-21

### Added
- **Validation-Tuned Threshold Calibration** (`wafbench/eval/calibration.py`) and upgraded neural training (padding-mask-aware pooling, sqrt-dampened class weights, label smoothing, linear warmup + cosine annealing LR).
- **Ablation A (Canonicalization Defense):** Deep canonicalization recovered `+0.45` to `+0.55` L3 Macro-F1 (`tfidf_lgbm`: `0.4241 → 0.9405`, `tiny_transformer`: `0.2550 → 0.8097`, `rules`: `0.3734 → 0.8265`).
- **Ablation B (Adversarial Training, L0–L2 → unseen L3):** Improved unseen L3 Macro-F1 by `+0.12` to `+0.15` while maintaining zero template leakage.
- **Batch Scaling `[1, 8, 32, 64]` & ONNX Runtime CPU Profiler** (`docs/figures/batch_scaling.png`): ONNX Runtime delivered `2.0×–2.5×` lower `batch=1` CPU p50; RTX 3050 CUDA hit `12,585 req/s` (`char_cnn`) and `7,744 req/s` (`tiny_transformer`) at `batch=64`.
- **Interactive Dark-Mode WAF Playground** (`GET /`) with 5 inert presets, live mutator, and canonicalization diff viewer.

## [1.0.0] — 2026-12-21

### Added
- Initial multi-package repository (`parsing`, `obfuscation`, `data`, `models`, `eval`, `serve`, `cli`).
- Six baseline detectors (`rules`, `tfidf_lr`, `tfidf_svc`, `tfidf_lgbm`, `char_cnn`, `tiny_transformer`) under unified `BaseDetector` API.
- Zero-leakage stratified synthetic corpus generator plus `CSIC2010Loader` and `HttpParamsCsvLoader` adapters.
- Evaluation harness with low-FPR recall (`0.1%` / `1.0%`), latency percentiles (`p50`/`p95`/`p99`), publication plots, FastAPI scoring API with Prometheus `/metrics`, and `Typer` + `Rich` CLI.
