"""Leakage-free adversarial training augmentation (L0-L2 only, never L3)."""

from __future__ import annotations

import random
from collections.abc import Sequence

from wafbench.obfuscation import ObfuscationLevel, ObfuscationPipeline
from wafbench.types import Sample


def build_adversarial_train_set(
    train_samples: Sequence[Sample],
    *,
    levels: Sequence[int] = (1, 2),
    benign_aug_ratio: float = 0.15,
    seed: int = 42,
    pipeline: ObfuscationPipeline | None = None,
) -> list[Sample]:
    """Augment training split with deterministic L1-L2 obfuscation copies.

    Every augmented sample keeps ``split="train"`` and its original
    ``template_id`` so ``assert_zero_template_leakage(adv_train, val, test)``
    continues to hold strictly. ``L3`` is explicitly disallowed so ``L3``
    remains an unseen heavy-evasion evaluation tier.
    """
    for lvl in levels:
        if lvl not in (1, 2):
            raise ValueError(
                f"Adversarial training augmentation only supports levels 1 and 2; got {lvl}."
            )

    pipe = pipeline or ObfuscationPipeline()
    rng = random.Random(seed)
    augmented: list[Sample] = list(train_samples)

    for idx, sample in enumerate(train_samples):
        if sample.label == "benign":
            if rng.random() < benign_aug_ratio:
                # Apply mild harmless encoding/whitespace variance to benign traffic
                # so models do not shortcut solely on encoding presence.
                benign_transforms = ["case_randomize"] if idx % 2 == 0 else ["url_encode"]
                mutated_req, applied = pipe.mutate_request(
                    sample.request,
                    level=ObfuscationLevel.L1,
                    seed=seed + idx * 19 + 503,
                    family="default",
                    transforms=benign_transforms,
                )
                augmented.append(
                    Sample(
                        sample_id=f"{sample.sample_id}_baug",
                        request=mutated_req,
                        label=sample.label,
                        label_id=sample.label_id,
                        template_id=sample.template_id,
                        split="train",
                        source=sample.source,
                        obfuscation_level=1,
                        transforms=applied,
                        metadata={"augmented_from": sample.sample_id},
                    )
                )
        else:
            for lvl in levels:
                mutated_req, applied = pipe.mutate_request(
                    sample.request,
                    level=ObfuscationLevel(lvl),
                    seed=seed + idx * 37 + lvl * 997,
                    family=sample.label,
                )
                augmented.append(
                    Sample(
                        sample_id=f"{sample.sample_id}_advL{lvl}",
                        request=mutated_req,
                        label=sample.label,
                        label_id=sample.label_id,
                        template_id=sample.template_id,
                        split="train",
                        source=sample.source,
                        obfuscation_level=lvl,
                        transforms=applied,
                        metadata={"augmented_from": sample.sample_id},
                    )
                )

    rng.shuffle(augmented)
    return augmented
