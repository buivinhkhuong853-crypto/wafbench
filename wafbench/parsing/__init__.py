"""RFC-oriented HTTP request parsing and canonicalization."""

from wafbench.parsing.canonicalizer import (
    canonicalize_text,
    collapse_whitespace,
    decode_html_entities,
    normalize_unicode,
    safe_url_decode,
    strip_null_bytes,
)
from wafbench.parsing.http_parser import HttpRequestParser

__all__ = [
    "HttpRequestParser",
    "canonicalize_text",
    "collapse_whitespace",
    "decode_html_entities",
    "normalize_unicode",
    "safe_url_decode",
    "strip_null_bytes",
]
