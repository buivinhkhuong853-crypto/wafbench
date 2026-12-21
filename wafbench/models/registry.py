"""Factory and persistence loader registry for all WAFBench detectors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from wafbench.models.base import BaseDetector
from wafbench.models.cascade import CascadeDetector
from wafbench.models.char_cnn import CharCnnBiGruDetector
from wafbench.models.classical import ClassicalMLDetector
from wafbench.models.rules import RuleRegexDetector
from wafbench.models.transformer import TinyTransformerDetector


def create_detector(model_type: str, name: str, **kwargs: Any) -> BaseDetector:
    """Instantiate a detector from its config ``model_type`` string."""
    mt = model_type.lower()
    if mt == "rules":
        return RuleRegexDetector(name=name, **kwargs)
    if mt in ("classical", "tfidf_lr", "tfidf_svc", "tfidf_lgbm", "tfidf_rf"):
        params = dict(kwargs)
        if "classifier_type" not in params:
            mapping = {
                "tfidf_lr": "logistic_regression",
                "tfidf_svc": "linear_svc",
                "tfidf_lgbm": "lightgbm",
                "tfidf_rf": "random_forest",
            }
            params["classifier_type"] = mapping.get(mt, "logistic_regression")
        return ClassicalMLDetector(name=name, **params)
    if mt == "char_cnn":
        return CharCnnBiGruDetector(name=name, **kwargs)
    if mt == "tiny_transformer":
        return TinyTransformerDetector(name=name, **kwargs)
    raise ValueError(
        f"Unknown model_type='{model_type}'. Expected one of: "
        "rules, classical, tfidf_lr, tfidf_svc, tfidf_lgbm, tfidf_rf, char_cnn, tiny_transformer."
    )


def load_detector(directory: str | Path) -> BaseDetector:
    """Load any persisted WAFBench detector by inspecting its metadata/config."""
    in_dir = Path(directory)
    meta_path = in_dir / "metadata.json"
    cfg_path = in_dir / "config.json"

    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        mtype = meta.get("model_type")
    elif cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        mtype = cfg.get("model_type")
    else:
        raise FileNotFoundError(f"No metadata.json or config.json found in {in_dir}")

    if mtype == "rules":
        return RuleRegexDetector.load(in_dir)
    if mtype == "classical":
        return ClassicalMLDetector.load(in_dir)
    if mtype == "char_cnn":
        return CharCnnBiGruDetector.load(in_dir)
    if mtype == "tiny_transformer":
        return TinyTransformerDetector.load(in_dir)
    if mtype == "cascade":
        return CascadeDetector.load(in_dir)
    raise ValueError(f"Unsupported persisted model_type='{mtype}' in {in_dir}")
