"""Validated YAML experiment configuration loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class ModelSpec(BaseModel):
    """Specification for a single detector model inside an experiment config."""

    name: str
    model_type: str
    params: dict[str, Any] = Field(default_factory=dict)


class ExperimentConfig(BaseModel):
    """Experiment configuration loaded from YAML."""

    experiment_name: str = "wafbench_experiment"
    seed: int = 42
    max_length: int = 512
    deep_canonicalize: bool = False
    models: list[ModelSpec] = Field(default_factory=list)


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    """Load and validate an experiment YAML configuration file."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in YAML config: {config_path}")
    return ExperimentConfig.model_validate(raw)
