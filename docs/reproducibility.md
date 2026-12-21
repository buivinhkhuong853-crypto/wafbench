# Reproducibility Guide

WAFBench is designed for deterministic, repeatable evaluation across CPU and consumer CUDA GPUs.

## Determinism Controls

- Global seeding via `wafbench.utils.set_global_seed(seed)` sets `PYTHONHASHSEED`, Python `random`, `numpy.random`, `torch.manual_seed`, `torch.cuda.manual_seed_all`, and enables deterministic cuDNN mode.
- Corpus generation (`wafbench generate --seed 42`) assigns templates to disjoint `train`, `val`, and `test` pools and enforces `assert_zero_template_leakage` before writing JSONL files.
- Obfuscation evaluation (`wafbench benchmark --seed 42`) derives per-sample, per-level seeds deterministically so every model is scored on the exact same mutated HTTP requests at `L0`, `L1`, `L2`, and `L3`.

## Exact Reproduction Steps

```bash
# 1. Generate zero-leakage corpus (1,200 benign test requests for 0.1% FPR resolution)
wafbench generate --output-dir data/corpus --train-size 3000 --val-size 1000 --test-size 2000 --seed 42

# 2. Train all model families
wafbench train --config configs/baseline.yaml --data-dir data/corpus --output-dir artifacts/models
wafbench train --config configs/char_cnn.yaml --data-dir data/corpus --output-dir artifacts/models
wafbench train --config configs/tiny_transformer.yaml --data-dir data/corpus --output-dir artifacts/models

# 3. Evaluate robustness across L0 -> L3 and profile CPU/GPU latency percentiles
wafbench benchmark --data-dir data/corpus --models-dir artifacts/models --output-dir reports --latency-runs 200 --seed 42
```

## Hardware & Variance Notes

- **Accuracy metrics** (F1, Macro-F1, ROC-AUC, Recall@FPR) are reproducible across CPU and CUDA runs for the same seed and software stack, with minor floating-point drift possible under mixed-precision (`torch.amp.autocast`) training.
- **Latency percentiles** (`p50`, `p95`, `p99`) depend heavily on host CPU frequency scaling, GPU clock boost, driver version, and background processes. Always compare models benchmarked in the same run and hardware metadata recorded inside `reports/benchmark_results.json`.
- **Synthetic vs. Real Data Caveat:** Default runs use the built-in inert synthetic corpus for zero-leakage stress testing and reproducibility. Results on real HTTP traffic (via `CSIC2010Loader` or `HttpParamsCsvLoader`) should be expected to show lower absolute F1 and wider variance across application frameworks.
