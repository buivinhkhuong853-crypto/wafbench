"""Ablation A (Canonicalization Defense) and Ablation B (Adversarial Training)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from wafbench.data.augmentation import build_adversarial_train_set
from wafbench.data.generator import assert_zero_template_leakage
from wafbench.eval.metrics import compute_classification_metrics, compute_robustness_drop
from wafbench.models.base import BaseDetector
from wafbench.models.char_cnn import CharCnnBiGruDetector
from wafbench.models.classical import ClassicalMLDetector
from wafbench.models.transformer import TinyTransformerDetector
from wafbench.obfuscation import ObfuscationLevel, ObfuscationPipeline
from wafbench.parsing import HttpRequestParser
from wafbench.types import AblationEntry, LevelMetrics, ParsedHttpRequest, Sample


def _build_level_requests(
    samples: Sequence[Sample],
    level: ObfuscationLevel,
    parser: HttpRequestParser,
    pipeline: ObfuscationPipeline,
    seed: int,
) -> list[ParsedHttpRequest]:
    parsed: list[ParsedHttpRequest] = []
    for idx, sample in enumerate(samples):
        if sample.label == "benign" or level == ObfuscationLevel.L0:
            req = sample.request
        else:
            req, _ = pipeline.mutate_request(
                sample.request,
                level=level,
                seed=seed + idx * 31 + int(level) * 1009,
                family=sample.label,
            )
        parsed.append(parser.parse(req))
    return parsed


def _eval_detector_levels(
    detector: BaseDetector,
    level_requests: dict[str, list[ParsedHttpRequest]],
    y_true: np.ndarray,
    variant: str,
    threshold: float,
) -> AblationEntry:
    levels: dict[str, LevelMetrics] = {}
    for key, reqs in level_requests.items():
        probas = detector.predict_proba(reqs)
        levels[key] = compute_classification_metrics(
            y_true,
            probas,
            level=int(key[1:]),
            threshold=threshold,
            classes=detector.classes,
        )
    return AblationEntry(
        detector_name=detector.name,
        variant=variant,
        calibrated_threshold=round(threshold, 6),
        levels=levels,
        robustness_drop_macro_f1=compute_robustness_drop(
            levels["L0"].macro_f1,
            levels["L3"].macro_f1,
        ),
        robustness_drop_binary_f1=compute_robustness_drop(
            levels["L0"].f1,
            levels["L3"].f1,
        ),
    )


def _clone_unfitted(detector: BaseDetector, suffix: str) -> BaseDetector:
    name = f"{detector.name}_{suffix}"
    if isinstance(detector, ClassicalMLDetector):
        return ClassicalMLDetector(
            name=name,
            classifier_type=detector.classifier_type,
            max_word_features=detector.max_word_features,
            max_char_features=detector.max_char_features,
            seed=detector.seed,
            classes=detector.classes,
        )
    if isinstance(detector, CharCnnBiGruDetector):
        return CharCnnBiGruDetector(
            name=name,
            max_len=detector.max_len,
            embed_dim=detector.embed_dim,
            conv_channels=detector.conv_channels,
            gru_hidden=detector.gru_hidden,
            dropout=detector.dropout,
            epochs=detector.epochs,
            batch_size=detector.batch_size,
            learning_rate=detector.learning_rate,
            weight_decay=detector.weight_decay,
            device=detector.device_info(),
            use_amp=detector.use_amp,
            seed=detector.seed,
            classes=detector.classes,
        )
    if isinstance(detector, TinyTransformerDetector):
        return TinyTransformerDetector(
            name=name,
            max_len=detector.max_len,
            d_model=detector.d_model,
            nhead=detector.nhead,
            num_layers=detector.num_layers,
            dim_feedforward=detector.dim_feedforward,
            dropout=detector.dropout,
            epochs=detector.epochs,
            batch_size=detector.batch_size,
            learning_rate=detector.learning_rate,
            weight_decay=detector.weight_decay,
            device=detector.device_info(),
            use_amp=detector.use_amp,
            seed=detector.seed,
            classes=detector.classes,
        )
    raise TypeError(f"Cannot clone detector type '{type(detector).__name__}' for adv training.")


def run_canonicalization_ablation(
    detectors: Sequence[BaseDetector],
    test_samples: Sequence[Sample],
    *,
    target_names: Sequence[str] = ("rules", "tfidf_lgbm", "tiny_transformer"),
    pipeline: ObfuscationPipeline | None = None,
    use_calibrated: bool = True,
    fixed_threshold: float = 0.5,
    seed: int = 42,
) -> list[AblationEntry]:
    """Ablation A: compare ``raw`` vs ``canonicalized`` parsing across L0 -> L3."""
    pipe = pipeline or ObfuscationPipeline()
    raw_parser = HttpRequestParser(deep_canonicalize=False)
    deep_parser = HttpRequestParser(deep_canonicalize=True)
    y_true = np.asarray([s.label_id for s in test_samples], dtype=np.int64)

    target_set = set(target_names)
    selected = [d for d in detectors if d.name in target_set]
    if not selected:
        selected = list(detectors)

    lvls = (
        ObfuscationLevel.L0,
        ObfuscationLevel.L1,
        ObfuscationLevel.L2,
        ObfuscationLevel.L3,
    )
    raw_requests = {
        f"L{int(lvl)}": _build_level_requests(test_samples, lvl, raw_parser, pipe, seed)
        for lvl in lvls
    }
    deep_requests = {
        f"L{int(lvl)}": _build_level_requests(test_samples, lvl, deep_parser, pipe, seed)
        for lvl in lvls
    }

    entries: list[AblationEntry] = []
    for detector in selected:
        thr = detector.calibrated_threshold if use_calibrated else fixed_threshold
        entries.append(_eval_detector_levels(detector, raw_requests, y_true, "raw", thr))
        entries.append(_eval_detector_levels(detector, deep_requests, y_true, "canonicalized", thr))
    return entries


def run_adversarial_training_ablation(
    train_samples: Sequence[Sample],
    val_samples: Sequence[Sample],
    test_samples: Sequence[Sample],
    clean_detectors: Sequence[BaseDetector],
    *,
    target_names: Sequence[str] = ("tfidf_lgbm", "char_cnn", "tiny_transformer"),
    adv_models_dir: str | Path | None = None,
    pipeline: ObfuscationPipeline | None = None,
    use_calibrated: bool = True,
    fixed_threshold: float = 0.5,
    seed: int = 42,
) -> list[AblationEntry]:
    """Ablation B: ``clean_train`` vs ``adv_train`` (L0-L2) evaluated on unseen L3."""
    pipe = pipeline or ObfuscationPipeline()
    parser = HttpRequestParser(deep_canonicalize=False)

    adv_train = build_adversarial_train_set(
        train_samples,
        levels=(1, 2),
        benign_aug_ratio=0.15,
        seed=seed,
        pipeline=pipe,
    )
    # Strictly verify zero template/wire leakage after adversarial augmentation.
    assert_zero_template_leakage(adv_train, list(val_samples), list(test_samples))

    x_adv_train = [parser.parse(s.request) for s in adv_train]
    y_adv_train = [s.label_id for s in adv_train]
    x_val = [parser.parse(s.request) for s in val_samples]
    y_val = [s.label_id for s in val_samples]
    y_test = np.asarray([s.label_id for s in test_samples], dtype=np.int64)

    lvls = (
        ObfuscationLevel.L0,
        ObfuscationLevel.L1,
        ObfuscationLevel.L2,
        ObfuscationLevel.L3,
    )
    test_requests = {
        f"L{int(lvl)}": _build_level_requests(test_samples, lvl, parser, pipe, seed) for lvl in lvls
    }

    target_set = set(target_names)
    selected = [d for d in clean_detectors if d.name in target_set]
    entries: list[AblationEntry] = []

    for clean_det in selected:
        clean_thr = clean_det.calibrated_threshold if use_calibrated else fixed_threshold
        entries.append(
            _eval_detector_levels(clean_det, test_requests, y_test, "clean_train", clean_thr)
        )

        adv_det = _clone_unfitted(clean_det, suffix="adv")
        adv_det.fit(x_adv_train, y_adv_train, val_requests=x_val, val_labels=y_val)
        if adv_models_dir is not None:
            adv_det.save(Path(adv_models_dir) / adv_det.name)

        adv_thr = adv_det.calibrated_threshold if use_calibrated else fixed_threshold
        adv_entry = _eval_detector_levels(adv_det, test_requests, y_test, "adv_train", adv_thr)
        # Group under original base detector name for side-by-side comparison.
        adv_entry.detector_name = clean_det.name
        entries.append(adv_entry)

    return entries
