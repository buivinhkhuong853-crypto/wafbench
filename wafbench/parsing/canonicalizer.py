"""Safe text canonicalization primitives for HTTP inspection."""

from __future__ import annotations

import html
import re
import unicodedata
import urllib.parse

from wafbench.types import CanonicalizationResult

_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")
_NULL_ENCODED_RE = re.compile(r"%00", flags=re.IGNORECASE)
_INLINE_COMMENT_RE = re.compile(r"/\*.*?\*/", flags=re.DOTALL)
_WHITESPACE_RE = re.compile(r"[\t\r\n\f\v ]+")


def strip_surrogates(text: str) -> tuple[str, int]:
    """Remove lone UTF-16 surrogate code points safely."""
    cleaned, count = _SURROGATE_RE.subn("", text)
    return cleaned, count


def safe_url_decode(text: str, max_passes: int = 1) -> tuple[str, int]:
    """Iteratively percent-decode valid %XX sequences without crashing.

    Malformed sequences (e.g., ``%ZZ``, trailing ``%2``) are preserved verbatim.
    Invalid UTF-8 byte sequences are replaced via ``errors='replace'``.
    """
    current = text
    passes = 0
    for _ in range(max(0, max_passes)):
        try:
            decoded = urllib.parse.unquote(current, encoding="utf-8", errors="replace")
        except Exception:
            break
        if decoded == current:
            break
        current = decoded
        passes += 1
    return current, passes


def normalize_unicode(text: str) -> tuple[str, bool]:
    """Normalize text with NFKC after removing lone surrogates."""
    cleaned, _ = strip_surrogates(text)
    normalized = unicodedata.normalize("NFKC", cleaned)
    return normalized, normalized != cleaned


def decode_html_entities(text: str) -> tuple[str, bool]:
    """Decode named and numeric HTML character references safely."""
    try:
        decoded = html.unescape(text)
    except Exception:
        return text, False
    return decoded, decoded != text


def strip_null_bytes(text: str) -> tuple[str, int]:
    """Strip literal NUL bytes and case-insensitive %00 tokens."""
    count = text.count("\x00")
    cleaned = text.replace("\x00", "")
    cleaned, encoded_count = _NULL_ENCODED_RE.subn("", cleaned)
    return cleaned, count + encoded_count


def collapse_whitespace(text: str) -> str:
    """Collapse control whitespace characters and runs of spaces."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def canonicalize_text(
    text: str,
    *,
    deep: bool = False,
    max_url_passes: int | None = None,
) -> CanonicalizationResult:
    """Canonicalize text with configurable depth.

    When ``deep=False`` (default edge-proxy mode), performs a single safe URL
    decode pass, removes lone surrogates, and records telemetry (null bytes,
    Unicode shifts, HTML entities, extra URL encoding passes) without erasing
    evasion markers that downstream detectors can use as features.

    When ``deep=True`` (deep normalization / reversibility mode), performs
    multi-pass URL decoding, HTML entity decoding, NFKC normalization,
    null-byte stripping, inline comment stripping, and whitespace collapsing.
    """
    current, surrogates_stripped = strip_surrogates(text)

    if max_url_passes is None:
        max_url_passes = 5 if deep else 1

    # Detect null bytes before decoding and after decoding.
    _, null_before = strip_null_bytes(current)

    decoded, url_passes = safe_url_decode(current, max_passes=max_url_passes)

    if not deep:
        # Telemetry check without mutating away structural evasion tokens.
        _, extra_passes = safe_url_decode(decoded, max_passes=2)
        total_passes = url_passes + extra_passes
        _, null_after = strip_null_bytes(decoded)
        _, unicode_changed = normalize_unicode(decoded)
        _, html_changed = decode_html_entities(decoded)
        return CanonicalizationResult(
            text=decoded,
            url_decode_passes=total_passes,
            unicode_changed=unicode_changed,
            html_entity_changed=html_changed,
            null_byte_count=max(null_before, null_after),
            surrogates_stripped=surrogates_stripped,
        )

    # Deep mode: iterative peel of URL / HTML / Unicode / null / comments.
    current = decoded
    total_passes = url_passes
    unicode_changed = False
    html_changed = False
    null_count = null_before

    for _ in range(3):
        current, extra_nulls = strip_null_bytes(current)
        null_count += extra_nulls

        current, h_changed = decode_html_entities(current)
        html_changed = html_changed or h_changed

        current, u_changed = normalize_unicode(current)
        unicode_changed = unicode_changed or u_changed

        next_decoded, extra_passes = safe_url_decode(current, max_passes=3)
        total_passes += extra_passes
        if next_decoded == current and not h_changed and not u_changed and extra_nulls == 0:
            break
        current = next_decoded

    current, extra_nulls = strip_null_bytes(current)
    null_count += extra_nulls
    current = _INLINE_COMMENT_RE.sub("", current)
    current = collapse_whitespace(current)

    return CanonicalizationResult(
        text=current,
        url_decode_passes=total_passes,
        unicode_changed=unicode_changed,
        html_entity_changed=html_changed,
        null_byte_count=null_count,
        surrogates_stripped=surrogates_stripped,
    )
