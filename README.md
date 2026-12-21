# WAFBench

**Adversarial Web-Attack Detection Benchmark & Calibrated Hybrid Cascade WAF**

![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![PyTorch 2.x](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CPU%20Accelerated-005CED)
![License: MIT](https://img.shields.io/badge/license-MIT-10b981)
![Code Style: ruff](https://img.shields.io/badge/code%20style-ruff-261230)
![Type Checked: mypy](https://img.shields.io/badge/types-mypy-2A6DB2)

WAFBench is a reproducible, end-to-end research and engineering framework comparing rule engines, classical ML (`TF-IDF`), character-level deep learning (`1D-CNN + BiGRU`), compact Transformers, and a **two-stage hybrid Cascade WAF** under inline latency budgets, strict low-FPR operating points (`0.1%` / `1.0%`), post-hoc probability calibration, black-box adaptive red-teaming, and live HTTP reverse-proxy deployment.

![WAFBench Interactive Playground](docs/figures/playground_demo.png)

## System Architecture

```mermaid
flowchart LR
    A["Dataset Loaders /<br/>Zero-Leakage Generator"] --> B["Obfuscation Pipeline<br/>(L0–L3 & Adaptive Beam)"]
    B --> C["RFC-Oriented HTTP Parser<br/>& Canonicalizer (raw/deep)"]
    C --> D["Unified BaseDetector API<br/>(Temperature / Platt Cal.)"]
    D --> D1["Rules (Regex)"]
    D --> D2["Classical ML (TF-IDF)"]
    D --> D3["Char-CNN + BiGRU (ONNX)"]
    D --> D4["Tiny Transformer (ONNX)"]
    D2 & D3 --> E["Two-Stage Cascade WAF<br/>(Stage 1 Gate → Stage 2)"]
    D1 & D2 & D3 & D4 & E --> F["Eval Harness<br/>(Ablations, CIs, McNemar, Red-Team)"]
    F --> G["Reports & Figures<br/>(JSON / MD / LaTeX / PNG)"]
    E --> H["Live Reverse-Proxy WAF<br/>(block/shadow + /_waf/ + JSONL)"]
```

## Key Research Findings (v3.0)

All numbers below come from real executions on **Intel Core** + **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (`PyTorch 2.11.0+cu128`, `ONNX Runtime 1.32.0`, `seed=42`, `2,000` test requests: `1,200` benign + `800` attack, zero template leakage, `B=1,000` stratified bootstrap iterations):

1. **Two-Stage Hybrid Cascade WAF (`cascade_waf`) leads the robustness–accuracy frontier:**
   Combining deep canonicalization + Platt-calibrated `tfidf_lgbm` (Stage 1) with ONNX-accelerated Temperature-scaled `char_cnn` (Stage 2, **only `4.6%` escalation rate**) achieved:
   - **`0.9594` L0 Macro-F1** `[0.9484, 0.9691]` and **`0.9287` R@0.1% FPR** `[0.9100, 0.9463]`
   - **`0.9025` L3 Macro-F1** `[0.8859, 0.9196]` (**`+0.4785`** vs. raw standalone `tfidf_lgbm`)
   - **McNemar's paired test vs. `tfidf_lgbm`:** `n01=219, n10=2, χ²=211.11, p < 0.000001` at `L3` (statistically significant); `n01=5, n10=0, p=0.0625` at `L0` (not significant at α = 0.05).
2. **Post-hoc Temperature & Platt calibration strongly reduces ECE on the worst-calibrated models:**
   - `char_cnn` (`T=0.45`): ECE **`0.1631 → 0.0314`** (`5.2×` lower), Brier `0.0703 → 0.0402`, L0 Macro-F1 **`0.9121`**.
   - `rules` (`a=3.03, b=-1.22`): ECE **`0.2496 → 0.0119`** (`21×` lower), Brier `0.1257 → 0.0532`.
   - `tiny_transformer` (regularized `dropout=0.2, wd=0.02`): `R@0.1% FPR` rose **`4.6×`** from v2.0 `0.0862` → **`0.3950`** (`ROC-AUC = 0.9766`, `ECE = 0.0729`).
3. **Black-Box Adaptive Red-Teamer (`Q=40, D=4`) breaks standalone WAFs; Cascade cuts ASR by >50%:**
   - Standalone `tfidf_lgbm` fell to **100.0% ASR** (`4.3` mean queries); `tiny_transformer` hit **94.3%** (`9.3`); `rules` hit **74.2%** (`13.0`); `char_cnn` hit **63.9%** (`21.3`).
   - **`cascade_waf` held ASR to `47.2%`**, requiring **`29.1` mean queries** (`6.8×` harder to evade than `tfidf_lgbm`).
   - Deep canonicalization cut `char_cnn → tiny_transformer` raw transfer from **`96% → 17%`**.
4. **Canonicalization + ONNX + CUDA GPU deliver practical deployment economics:**
   - **Ablation A (deep canonicalization at L3):** `rules` `+0.4531`, `tfidf_lgbm` `+0.5165` (`0.4240 → 0.9405`), `tiny_transformer` `+0.5539` (`0.2828 → 0.8367`).
   - **ONNX Runtime CPU (`batch=1`):** `tiny_transformer` p50 **`1.89 ms` / p95 `2.29 ms`** (`521 req/s`); `char_cnn` p50 **`4.34 ms`** (`2.2×` faster than PyTorch CPU).
   - **RTX 3050 CUDA (`batch=64`):** `char_cnn` reaches **`11,755 req/s`** (`0.092 ms/req` p95); `tiny_transformer` reaches **`7,684 req/s`** (`0.137 ms/req` p95).

## Real v3.0 Evaluation Summary

Full artifacts: [reports/benchmark_report.md](reports/benchmark_report.md) | [reports/benchmark_table.tex](reports/benchmark_table.tex) | [reports/benchmark_results.json](reports/benchmark_results.json).

| Model | L0 Macro-F1 [95% CI] | L3 Macro-F1 [95% CI] | ROC-AUC | R@0.1% FPR | ECE (raw→cal) | CPU p95 (ms) | Esc % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cascade_waf`** | **0.9594** [0.948, 0.969] | **0.9025** [0.886, 0.920] | 0.9988 | **0.9287** | — | 9.901 | **4.6%** |
| `tfidf_lgbm` | 0.9564 [0.946, 0.966] | 0.4240 [0.395, 0.450] | **0.9992** | 0.9225 | 0.048→0.077 | 2.541 | — |
| `rules` | 0.9192 [0.904, 0.933] | 0.3734 [0.344, 0.396] | 0.9281 | 0.8562 | 0.250→**0.012** | **0.103** | — |
| `char_cnn` | 0.9121 [0.899, 0.925] | 0.3173 [0.295, 0.337] | 0.9716 | 0.8950 | 0.163→**0.031** | 15.055 | — |
| `tfidf_svc` | 0.8136 [0.800, 0.827] | 0.3959 [0.367, 0.421] | 0.9286 | 0.8625 | 0.139→0.143 | 3.224 | — |
| `tiny_transformer` | 0.8063 [0.786, 0.826] | 0.2828 [0.265, 0.300] | 0.9766 | 0.3950 | 0.072→0.073 | 3.868 | — |
| `tfidf_lr` | 0.7885 [0.776, 0.801] | 0.4391 [0.408, 0.470] | 0.8984 | 0.7425 | 0.198→0.136 | 1.457 | — |

### Black-Box Adaptive Red-Teamer (`Q=40, D=4`)

| Target Model | Tested | Init Blocked | Evaded | ASR | Mean Queries | Mean Depth |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`cascade_waf`** | 40 | 36 | 17 | **47.2%** | **29.1** | 1.59 |
| `char_cnn` | 40 | 36 | 23 | 63.9% | 21.3 | 1.57 |
| `rules` | 40 | 31 | 23 | 74.2% | 13.0 | 1.00 |
| `tiny_transformer` | 40 | 35 | 33 | 94.3% | 9.3 | 1.24 |
| `tfidf_lgbm` | 40 | 36 | 36 | 100.0% | 4.3 | 1.00 |

## Limitations & Threats to Validity

1. **Synthetic corpus caveat:** Headline metrics are measured on the deterministic, strictly inert synthetic corpus with template-disjoint splits. Public-dataset adapters (`CSIC2010Loader` and `HttpParamsCsvLoader` in `wafbench/data/loaders.py`) are implemented for external validation but are not yet reported in the main table; real production traffic exhibits broader lexical variance and lower absolute F1.
2. **Canonicalization attribution in `cascade_waf`:** In the main summary table, `cascade_waf` applies Deep Canonicalization at Stage 1 while standalone `tfidf_lgbm` scores raw inputs. Most of the L3 Macro-F1 jump (`0.4240 → 0.9025`) comes from canonicalization rather than Stage 2 alone — in Ablation A, `canonicalized + tfidf_lgbm` already achieves **`0.9405`** L3 Macro-F1 (see [reports/benchmark_report.md](reports/benchmark_report.md)). Stage 2's distinct value is improving borderline L0 decisions (`0.9564 → 0.9594`, `R@0.1%`: `0.9225 → 0.9287`) and adaptive red-team resilience (`47.2%` vs. `100.0%` ASR).
3. **Statistical significance, calibration regressions & latency tradeoff:**
   - On clean `L0` traffic, `cascade_waf` vs. `tfidf_lgbm` (`n01=5, n10=0, p=0.0625`) is **not** statistically significant at α = 0.05.
   - Post-hoc Platt/Temperature calibration slightly *increased* ECE on `tfidf_lgbm` (`0.048 → 0.077`), `tfidf_svc` (`0.139 → 0.143`), and `tiny_transformer` (`0.072 → 0.073`); `cascade_waf` ECE is not reported (`—`).
   - `cascade_waf` trades tail latency (**CPU p95 `2.541 → 9.901 ms`**) due to deep canonicalization plus Stage 2 ONNX escalation on the `4.6%` ambiguous tail.

## Benchmark Figures

![Cascade WAF Pareto Frontier](reports/figures/cascade_pareto.png)

![Reliability Diagrams Raw vs Post-Hoc Calibrated](reports/figures/reliability_diagrams.png)

![Black-Box Adaptive Evasion Transferability Heatmap](reports/figures/evasion_transfer_matrix.png)

![Batch Throughput Scaling and Amortized Latency](docs/figures/batch_scaling.png)

![Ablation A and B Robustness Comparison](reports/figures/ablation_robustness.png)

<details>
<summary>Additional plots (ROC curves, L0–L3 degradation, standalone latency vs. F1)</summary>

![ROC Curves and Low-FPR Operating Regime](reports/figures/roc_curves.png)

![Adversarial Obfuscation Degradation L0 to L3](reports/figures/obfuscation_degradation.png)

![Latency vs Macro-F1 at L0 and L3](reports/figures/latency_vs_f1.png)

</details>

## Quickstart

Model weights (`artifacts/models/`) are intentionally excluded from git. Regenerate them locally, then launch the UI or reverse proxy:

```bash
# 1. Install package with dev & ONNX Runtime CPU extras
pip install -e ".[dev,onnx]"

# 2. Generate corpus, train models, build cascade & launch playground UI
wafbench generate --output-dir data/corpus --seed 42 && wafbench train --config configs/baseline.yaml --data-dir data/corpus --output-dir artifacts/models && wafbench train --config configs/char_cnn.yaml --data-dir data/corpus --output-dir artifacts/models && wafbench train --config configs/tiny_transformer.yaml --data-dir data/corpus --output-dir artifacts/models && wafbench cascade --models-dir artifacts/models --data-dir data/corpus --output-dir artifacts/models/cascade_waf && wafbench serve --models-dir artifacts/models --primary cascade_waf --port 8000

# 3. Or run the live Reverse-Proxy WAF + inert echo upstream via Docker Compose
docker compose up --build
```

The dark-mode UI (at `GET /` on `wafbench serve` and `GET /_waf/` on `wafbench proxy`) includes **Playground** (with sliding-window occlusion saliency), **Adaptive Red-Teamer** (1-click in-browser beam search), and **Live Telemetry** (rolling RPS, allow/block/escalation counters, and JSONL audit log viewer).

## Ethical & Defensive-Use Notice

WAFBench is built exclusively for **defensive security research, model evaluation, and education**. All built-in synthetic attack templates, playground presets, and adaptive red-teamer fixtures are strictly inert, defanged placeholders (dummy SQL identifiers like `bench_tbl`, RFC 5737 test-net IPs `192.0.2.x`, `.invalid` domains, dummy sandbox paths, and no-op command stubs). The adaptive red-teamer runs strictly in-process against local detector objects and sends zero network probes. Do not use this repository to target systems without explicit authorization.

## Documentation

- [CHANGELOG.md](CHANGELOG.md) — Release history (`v1.0.0`, `v2.0.0`, `v3.0.0`)
- [docs/threat_model.md](docs/threat_model.md) — High-level categories, trust boundaries, and scope
- [docs/reproducibility.md](docs/reproducibility.md) — Deterministic seeding, commands, and variance notes
- [CONTRIBUTING.md](CONTRIBUTING.md) — Dev setup, verification gates, and extension guide
- [LICENSE](LICENSE) — MIT License

## Citation

```bibtex
@software{wafbench2026,
  title   = {WAFBench: Adversarial Web-Attack Detection Benchmark and Calibrated Hybrid Cascade WAF},
  author  = {WAFBench Contributors},
  year    = {2026},
  version = {3.0.0},
  license = {MIT}
}
```
