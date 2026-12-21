"""Unified detector interface and concrete model implementations."""

from wafbench.models.base import BaseDetector
from wafbench.models.cascade import CascadeDetector
from wafbench.models.char_cnn import CharCnnBiGruDetector
from wafbench.models.classical import ClassicalMLDetector
from wafbench.models.registry import create_detector, load_detector
from wafbench.models.rules import RuleRegexDetector
from wafbench.models.transformer import TinyTransformerDetector
from wafbench.models.vocab import CharVocab

__all__ = [
    "BaseDetector",
    "CascadeDetector",
    "CharCnnBiGruDetector",
    "CharVocab",
    "ClassicalMLDetector",
    "RuleRegexDetector",
    "TinyTransformerDetector",
    "create_detector",
    "load_detector",
]
