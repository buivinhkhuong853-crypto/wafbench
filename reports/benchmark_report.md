# WAFBench Evaluation Report (v3.0.0)

- **Generated:** `2026-12-21T12:07:29.038106+00:00`
- **Dataset:** `data/corpus` (2000 test requests: 1200 benign, 800 attack)
- **Threshold Mode:** `validation-calibrated per model` (fallback `0.50`)
- **Hardware:** `Intel64 Family 6 Model 186 Stepping 2, GenuineIntel` | GPU: `NVIDIA GeForce RTX 3050 6GB Laptop GPU` | PyTorch: `2.11.0+cu128`

## 1. Clean Traffic Accuracy & Low-FPR Operating Points (L0)

| Model | Thr (cal) | Precision | Recall | Binary F1 | Macro-F1 | ROC-AUC | R@FPR=0.1% | R@FPR=1.0% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cascade_waf` | 0.670 | 1.0000 | 0.9287 | 0.9631 | 0.9594 | 0.9988 | 0.9287 | 0.9313 |
| `char_cnn` | 0.100 | 0.8796 | 0.9313 | 0.9047 | 0.9121 | 0.9716 | 0.8950 | 0.9100 |
| `rules` | 0.500 | 1.0000 | 0.8562 | 0.9226 | 0.9192 | 0.9281 | 0.8562 | 0.8562 |
| `tfidf_lgbm` | 0.670 | 1.0000 | 0.9225 | 0.9597 | 0.9564 | 0.9992 | 0.9225 | 1.0000 |
| `tfidf_lr` | 0.200 | 0.5608 | 0.8650 | 0.6804 | 0.7885 | 0.8984 | 0.7425 | 0.7675 |
| `tfidf_svc` | 0.230 | 0.6413 | 0.8625 | 0.7356 | 0.8136 | 0.9286 | 0.8625 | 0.8625 |
| `tiny_transformer` | 0.984 | 0.9338 | 0.8812 | 0.9068 | 0.8063 | 0.9766 | 0.3950 | 0.5900 |

## 2. Adversarial Obfuscation Robustness (L0 → L3)

| Model | L0 Macro-F1 | L1 Macro-F1 | L2 Macro-F1 | L3 Macro-F1 | ΔF1 (Macro) | ΔF1 (Binary) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cascade_waf` | 0.9594 | 0.9564 | 0.9594 | 0.9025 | +0.0570 | -0.0027 |
| `char_cnn` | 0.9121 | 0.8654 | 0.5405 | 0.3173 | +0.5949 | +0.1445 |
| `rules` | 0.9192 | 0.9192 | 0.4323 | 0.3734 | +0.5458 | +0.5997 |
| `tfidf_lgbm` | 0.9564 | 0.9564 | 0.4988 | 0.4240 | +0.5324 | +0.1627 |
| `tfidf_lr` | 0.7885 | 0.7885 | 0.6532 | 0.4391 | +0.3494 | +0.1234 |
| `tfidf_svc` | 0.8136 | 0.8136 | 0.4733 | 0.3959 | +0.4177 | +0.3805 |
| `tiny_transformer` | 0.8063 | 0.7560 | 0.3450 | 0.2828 | +0.5236 | +0.5816 |

## 3. Inference Latency, Throughput & Model Footprint

| Model | Device | p50 (ms) | p95 (ms) | p99 (ms) | 1-req/s | Batch req/s | Params | Size (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cascade_waf` | cpu | 2.360 | 9.901 | 11.871 | 326 | 1461 | 317.1K | 3.226 |
| `char_cnn` | cpu | 10.694 | 15.055 | 17.831 | 90 | 858 | 313.4K | 1.204 |
| `char_cnn` | cuda | 1.786 | 4.003 | 4.396 | 424 | 8276 | 313.4K | 1.204 |
| `rules` | cpu | 0.071 | 0.103 | 0.140 | 13356 | 19059 | 20 | 0.001 |
| `tfidf_lgbm` | cpu | 2.282 | 2.541 | 2.589 | 432 | 1674 | 3.7K | 0.816 |
| `tfidf_lr` | cpu | 1.212 | 1.457 | 1.845 | 809 | 4404 | 127.0K | 0.678 |
| `tfidf_svc` | cpu | 2.575 | 3.224 | 3.912 | 369 | 3284 | 380.9K | 1.265 |
| `tiny_transformer` | cpu | 2.420 | 3.868 | 5.188 | 386 | 705 | 539.3K | 2.072 |
| `tiny_transformer` | cuda | 2.840 | 3.818 | 4.512 | 336 | 6487 | 539.3K | 2.072 |

## 1b. Validation Threshold Calibration Summary

| Model | Thr@Macro-F1 | Thr@0.1% FPR | Thr@1.0% FPR | Val F1 (0.50) | Val F1 (tuned) | Val FPR (tuned) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cascade_waf` | 0.670 | 0.982 | 0.982 | 0.8264 | 0.8468 | 0.0660 |
| `char_cnn` | 0.100 | 0.060 | 0.050 | 0.9381 | 1.0000 | 0.0000 |
| `rules` | 0.500 | 0.090 | 0.090 | 1.0000 | 1.0000 | 0.0000 |
| `tfidf_lgbm` | 0.670 | 0.987 | 0.975 | 0.6654 | 0.7042 | 0.0660 |
| `tfidf_lr` | 0.200 | 0.700 | 0.670 | 0.5476 | 0.7765 | 0.4500 |
| `tfidf_svc` | 0.230 | 0.560 | 0.540 | 0.6493 | 0.7765 | 0.4500 |
| `tiny_transformer` | 0.984 | 0.995 | 0.994 | 0.9098 | 0.9602 | 0.0640 |

## 4. Per-Class F1 Breakdown (Clean L0)

| Model | benign | sqli | xss | ssrf | path_traversal | cmdi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cascade_waf` | 0.9768 | 0.9905 | 0.7925 | 1.0000 | 1.0000 | 0.9969 |
| `char_cnn` | 0.9333 | 1.0000 | 0.7721 | 0.9907 | 1.0000 | 0.7767 |
| `rules` | 0.9543 | 1.0000 | 1.0000 | 1.0000 | 0.8060 | 0.7549 |
| `tfidf_lgbm` | 0.9748 | 0.9744 | 0.7925 | 1.0000 | 1.0000 | 0.9969 |
| `tfidf_lr` | 0.6694 | 1.0000 | 0.8015 | 1.0000 | 1.0000 | 0.2602 |
| `tfidf_svc` | 0.7665 | 1.0000 | 0.7925 | 1.0000 | 1.0000 | 0.3226 |
| `tiny_transformer` | 0.9407 | 0.9877 | 0.3069 | 0.8939 | 1.0000 | 0.7088 |

## 5. Confusion Matrices (Clean L0)

Rows = ground-truth class, Columns = predicted class (`benign, sqli, xss, ssrf, path_traversal, cmdi`).

### `cascade_waf`

| True \ Pred | benign | sqli | xss | ssrf | path_traversal | cmdi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| benign | 1200 | 0 | 0 | 0 | 0 | 0 |
| sqli | 2 | 157 | 0 | 0 | 0 | 1 |
| xss | 55 | 0 | 105 | 0 | 0 | 0 |
| ssrf | 0 | 0 | 0 | 160 | 0 | 0 |
| path_traversal | 0 | 0 | 0 | 0 | 160 | 0 |
| cmdi | 0 | 0 | 0 | 0 | 0 | 160 |

### `char_cnn`

| True \ Pred | benign | sqli | xss | ssrf | path_traversal | cmdi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| benign | 1098 | 0 | 7 | 3 | 0 | 92 |
| sqli | 0 | 160 | 0 | 0 | 0 | 0 |
| xss | 55 | 0 | 105 | 0 | 0 | 0 |
| ssrf | 0 | 0 | 0 | 160 | 0 | 0 |
| path_traversal | 0 | 0 | 0 | 0 | 160 | 0 |
| cmdi | 0 | 0 | 0 | 0 | 0 | 160 |

### `rules`

| True \ Pred | benign | sqli | xss | ssrf | path_traversal | cmdi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| benign | 1200 | 0 | 0 | 0 | 0 | 0 |
| sqli | 0 | 160 | 0 | 0 | 0 | 0 |
| xss | 0 | 0 | 160 | 0 | 0 | 0 |
| ssrf | 0 | 0 | 0 | 160 | 0 | 0 |
| path_traversal | 52 | 0 | 0 | 0 | 108 | 0 |
| cmdi | 63 | 0 | 0 | 0 | 0 | 97 |

### `tfidf_lgbm`

| True \ Pred | benign | sqli | xss | ssrf | path_traversal | cmdi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| benign | 1200 | 0 | 0 | 0 | 0 | 0 |
| sqli | 7 | 152 | 0 | 0 | 0 | 1 |
| xss | 55 | 0 | 105 | 0 | 0 | 0 |
| ssrf | 0 | 0 | 0 | 160 | 0 | 0 |
| path_traversal | 0 | 0 | 0 | 0 | 160 | 0 |
| cmdi | 0 | 0 | 0 | 0 | 0 | 160 |

### `tfidf_lr`

| True \ Pred | benign | sqli | xss | ssrf | path_traversal | cmdi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| benign | 658 | 0 | 0 | 0 | 0 | 542 |
| sqli | 0 | 160 | 0 | 0 | 0 | 0 |
| xss | 53 | 0 | 107 | 0 | 0 | 0 |
| ssrf | 0 | 0 | 0 | 160 | 0 | 0 |
| path_traversal | 0 | 0 | 0 | 0 | 160 | 0 |
| cmdi | 55 | 0 | 0 | 0 | 0 | 105 |

### `tfidf_svc`

| True \ Pred | benign | sqli | xss | ssrf | path_traversal | cmdi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| benign | 814 | 0 | 0 | 0 | 0 | 386 |
| sqli | 0 | 160 | 0 | 0 | 0 | 0 |
| xss | 55 | 0 | 105 | 0 | 0 | 0 |
| ssrf | 0 | 0 | 0 | 160 | 0 | 0 |
| path_traversal | 0 | 0 | 0 | 0 | 160 | 0 |
| cmdi | 55 | 0 | 0 | 0 | 0 | 105 |

### `tiny_transformer`

| True \ Pred | benign | sqli | xss | ssrf | path_traversal | cmdi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| benign | 1150 | 4 | 0 | 12 | 0 | 34 |
| sqli | 0 | 160 | 0 | 0 | 0 | 0 |
| xss | 64 | 0 | 29 | 26 | 0 | 41 |
| ssrf | 0 | 0 | 0 | 160 | 0 | 0 |
| path_traversal | 0 | 0 | 0 | 0 | 160 | 0 |
| cmdi | 31 | 0 | 0 | 0 | 0 | 129 |

## 6. Batch Scaling & ONNX Runtime Profiling

| Model | Device | Runtime | Batch | p50 (ms) | p95 (ms) | p95/req (ms) | Throughput (req/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `char_cnn` | cpu | pytorch | 1 | 9.698 | 10.838 | 10.838 | 104 |
| `char_cnn` | cpu | pytorch | 8 | 18.382 | 22.598 | 2.825 | 430 |
| `char_cnn` | cpu | pytorch | 32 | 39.815 | 44.825 | 1.401 | 819 |
| `char_cnn` | cpu | pytorch | 64 | 66.944 | 82.217 | 1.285 | 938 |
| `char_cnn` | cuda | pytorch | 1 | 4.282 | 5.113 | 5.113 | 234 |
| `char_cnn` | cuda | pytorch | 8 | 2.647 | 9.564 | 1.196 | 1582 |
| `char_cnn` | cuda | pytorch | 32 | 3.625 | 3.863 | 0.121 | 8837 |
| `char_cnn` | cuda | pytorch | 64 | 5.373 | 5.879 | 0.092 | 11755 |
| `char_cnn` | cpu | onnxruntime | 1 | 4.338 | 5.213 | 5.213 | 263 |
| `char_cnn` | cpu | onnxruntime | 8 | 8.755 | 11.246 | 1.406 | 885 |
| `char_cnn` | cpu | onnxruntime | 32 | 23.160 | 27.635 | 0.864 | 1366 |
| `char_cnn` | cpu | onnxruntime | 64 | 51.167 | 53.806 | 0.841 | 1256 |
| `tfidf_lgbm` | cpu | cpu | 1 | 2.429 | 2.824 | 2.824 | 393 |
| `tfidf_lgbm` | cpu | cpu | 8 | 4.995 | 5.397 | 0.675 | 1604 |
| `tfidf_lgbm` | cpu | cpu | 32 | 12.437 | 13.141 | 0.411 | 2487 |
| `tfidf_lgbm` | cpu | cpu | 64 | 21.286 | 43.649 | 0.682 | 2741 |
| `tiny_transformer` | cpu | pytorch | 1 | 2.703 | 3.557 | 3.557 | 380 |
| `tiny_transformer` | cpu | pytorch | 8 | 8.227 | 14.373 | 1.797 | 852 |
| `tiny_transformer` | cpu | pytorch | 32 | 44.739 | 53.168 | 1.661 | 735 |
| `tiny_transformer` | cpu | pytorch | 64 | 92.487 | 109.574 | 1.712 | 700 |
| `tiny_transformer` | cuda | pytorch | 1 | 3.458 | 3.591 | 3.591 | 297 |
| `tiny_transformer` | cuda | pytorch | 8 | 2.623 | 3.498 | 0.437 | 2710 |
| `tiny_transformer` | cuda | pytorch | 32 | 4.741 | 5.098 | 0.159 | 6739 |
| `tiny_transformer` | cuda | pytorch | 64 | 8.232 | 8.749 | 0.137 | 7684 |
| `tiny_transformer` | cpu | onnxruntime | 1 | 1.890 | 2.290 | 2.290 | 521 |
| `tiny_transformer` | cpu | onnxruntime | 8 | 9.578 | 12.482 | 1.560 | 817 |
| `tiny_transformer` | cpu | onnxruntime | 32 | 36.000 | 40.785 | 1.274 | 901 |
| `tiny_transformer` | cpu | onnxruntime | 64 | 79.305 | 85.707 | 1.339 | 826 |

## 7. Ablation A — Canonicalization Defense (`raw` vs `canonicalized`)

| Model | Variant | Thr | L0 F1 | L1 F1 | L2 F1 | L3 F1 | ΔF1 (L0→L3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `rules` | `raw` | 0.500 | 0.9192 | 0.9192 | 0.4323 | 0.3734 | +0.5458 |
| `rules` | `canonicalized` | 0.500 | 0.9192 | 0.9192 | 0.9192 | 0.8265 | +0.0927 |
| `tfidf_lgbm` | `raw` | 0.670 | 0.9564 | 0.9564 | 0.4988 | 0.4240 | +0.5324 |
| `tfidf_lgbm` | `canonicalized` | 0.670 | 0.9564 | 0.9564 | 0.9564 | 0.9405 | +0.0159 |
| `tiny_transformer` | `raw` | 0.984 | 0.8063 | 0.7560 | 0.3450 | 0.2828 | +0.5236 |
| `tiny_transformer` | `canonicalized` | 0.984 | 0.8063 | 0.7587 | 0.8087 | 0.8367 | -0.0304 |

## 8. Ablation B — Adversarial Training (`clean_train` vs `adv_train`, unseen L3)

| Model | Variant | Thr | L0 F1 | L1 F1 | L2 F1 | L3 F1 | ΔF1 (L0→L3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `char_cnn` | `clean_train` | 0.100 | 0.9121 | 0.8654 | 0.5405 | 0.3173 | +0.5949 |
| `char_cnn` | `adv_train` | 0.110 | 0.6896 | 0.7154 | 0.7941 | 0.3893 | +0.3003 |
| `tfidf_lgbm` | `clean_train` | 0.670 | 0.9564 | 0.9564 | 0.4988 | 0.4240 | +0.5324 |
| `tfidf_lgbm` | `adv_train` | 0.540 | 0.8436 | 0.8436 | 0.9608 | 0.5479 | +0.2958 |
| `tiny_transformer` | `clean_train` | 0.984 | 0.8063 | 0.7560 | 0.3450 | 0.2828 | +0.5236 |
| `tiny_transformer` | `adv_train` | 0.508 | 0.6164 | 0.6068 | 0.8130 | 0.3888 | +0.2276 |

## 9. Post-Hoc Probability Calibration (Temperature & Platt Scaling)

| Model | Method | Param | ECE (raw→cal) | Brier (raw→cal) | R@0.1% (raw→cal) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `char_cnn` | `temperature` | T=0.45 | 0.1631 → 0.0314 | 0.0703 → 0.0402 | 0.8950 → 0.8950 |
| `rules` | `platt` | a=3.03, b=-1.22 | 0.2496 → 0.0119 | 0.1257 → 0.0532 | 0.8562 → 0.8562 |
| `tfidf_lgbm` | `platt` | a=0.27, b=0.81 | 0.0476 → 0.0770 | 0.0350 → 0.0181 | 0.9225 → 0.9225 |
| `tfidf_lr` | `platt` | a=1.32, b=-0.62 | 0.1979 → 0.1355 | 0.1445 → 0.1192 | 0.7425 → 0.7425 |
| `tfidf_svc` | `platt` | a=1.11, b=0.25 | 0.1392 → 0.1431 | 0.0878 → 0.0926 | 0.8625 → 0.8625 |
| `tiny_transformer` | `temperature` | T=1.00 | 0.0722 → 0.0729 | 0.0527 → 0.0528 | 0.3950 → 0.3950 |

## 10. Stratified Bootstrap 95% Confidence Intervals & Significance

| Model | L0 Macro-F1 [95% CI] | L0 R@0.1% [95% CI] | L3 Macro-F1 [95% CI] | Esc Rate |
| :--- | :---: | :---: | :---: | :---: |
| `cascade_waf` | 0.9594 [0.9484, 0.9691] | 0.9287 [0.9100, 0.9463] | 0.9025 [0.8859, 0.9196] | 4.6% |
| `char_cnn` | 0.9121 [0.8989, 0.9249] | 0.8950 [0.8738, 0.9175] | 0.3173 [0.2954, 0.3373] | — |
| `rules` | 0.9192 [0.9042, 0.9332] | 0.8562 [0.8313, 0.8812] | 0.3734 [0.3444, 0.3957] | — |
| `tfidf_lgbm` | 0.9564 [0.9455, 0.9663] | 0.9225 [0.9038, 0.9413] | 0.4240 [0.3946, 0.4499] | — |
| `tfidf_lr` | 0.7885 [0.7760, 0.8008] | 0.7425 [0.7113, 0.7750] | 0.4391 [0.4082, 0.4695] | — |
| `tfidf_svc` | 0.8136 [0.7999, 0.8272] | 0.8625 [0.8375, 0.8862] | 0.3959 [0.3672, 0.4214] | — |
| `tiny_transformer` | 0.8063 [0.7858, 0.8258] | 0.3950 [0.3575, 0.4313] | 0.2828 [0.2648, 0.3003] | — |

### McNemar Paired Significance Tests

| Model A | Model B | Level | n01 | n10 | χ² | p-value | Sig (α=0.05) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `tfidf_lgbm` | `cascade_waf` | L0 | 5 | 0 | 3.20 | 0.062500 | no |
| `tfidf_lgbm` | `cascade_waf` | L3 | 219 | 2 | 211.11 | 0.000000 | yes |

## 11. Black-Box Adaptive Red-Teamer (Q=40, D=4)

| Target Model | Tested | Init Blocked | Evaded | ASR | Mean Queries | Mean Depth |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cascade_waf` | 40 | 36 | 17 | 47.2% | 29.1 | 1.59 |
| `char_cnn` | 40 | 36 | 23 | 63.9% | 21.3 | 1.57 |
| `rules` | 40 | 31 | 23 | 74.2% | 13.0 | 1.00 |
| `tfidf_lgbm` | 40 | 36 | 36 | 100.0% | 4.3 | 1.00 |
| `tiny_transformer` | 40 | 35 | 33 | 94.3% | 9.3 | 1.24 |

### Raw Transfer Matrix (Row = Source, Col = Target, ASR %)

| Source \ Target | cascade_waf | char_cnn | rules | tfidf_lgbm | tiny_transformer |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `cascade_waf` | 100% | 12% | 100% | 100% | 41% |
| `char_cnn` | 9% | 91% | 78% | 35% | 96% |
| `rules` | 30% | 43% | 100% | 61% | 52% |
| `tfidf_lgbm` | 28% | 19% | 72% | 100% | 50% |
| `tiny_transformer` | 9% | 36% | 67% | 48% | 100% |

### Deep-Canonicalized Transfer Matrix (Row = Source, Col = Target, ASR %)

| Source \ Target | cascade_waf | char_cnn | rules | tfidf_lgbm | tiny_transformer |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `cascade_waf` | 100% | 12% | 94% | 100% | 41% |
| `char_cnn` | 9% | 9% | 30% | 9% | 17% |
| `rules` | 30% | 26% | 30% | 43% | 35% |
| `tfidf_lgbm` | 28% | 6% | 47% | 36% | 25% |
| `tiny_transformer` | 9% | 9% | 30% | 9% | 27% |

