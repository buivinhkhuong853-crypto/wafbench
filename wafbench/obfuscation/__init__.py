"""Deterministic adversarial obfuscation transforms and composable pipeline."""

from wafbench.obfuscation.pipeline import ObfuscationLevel, ObfuscationPipeline
from wafbench.obfuscation.transforms import (
    TRANSFORM_REGISTRY,
    case_randomize_transform,
    comment_split_transform,
    hex_charcode_transform,
    html_entity_encode_transform,
    null_byte_insert_transform,
    unicode_fullwidth_transform,
    url_encode_transform,
    whitespace_sub_transform,
)

__all__ = [
    "TRANSFORM_REGISTRY",
    "ObfuscationLevel",
    "ObfuscationPipeline",
    "case_randomize_transform",
    "comment_split_transform",
    "hex_charcode_transform",
    "html_entity_encode_transform",
    "null_byte_insert_transform",
    "unicode_fullwidth_transform",
    "url_encode_transform",
    "whitespace_sub_transform",
]
