"""Deterministic payload evasion transforms for robustness benchmarking."""

from __future__ import annotations

import random
import re
from collections.abc import Callable

TransformFn = Callable[[str, random.Random], str]

_SPLIT_KEYWORDS = (
    "UNION",
    "SELECT",
    "WHERE",
    "FROM",
    "ORDER",
    "HAVING",
    "CONCAT",
    "SCRIPT",
    "ONERROR",
    "ONLOAD",
    "ALERT",
    "IFRAME",
    "OBJECT",
    "EXEC",
    "PROBE",
    "LOCAL",
    "HTTP",
    "FETCH",
)

_KEYWORD_RE = re.compile(
    r"\b(" + "|".join(re.escape(kw) for kw in _SPLIT_KEYWORDS) + r")\b",
    flags=re.IGNORECASE,
)

_SYNTAX_CHARS = set("<>\"'();/\\:=&|?.,- ")
_HTML_ENTITY_MAP = {
    "<": ("&#60;", "&#x3c;"),
    ">": ("&#62;", "&#x3e;"),
    '"': ("&#34;", "&#x22;"),
    "'": ("&#39;", "&#x27;"),
    "/": ("&#47;", "&#x2f;"),
    "(": ("&#40;", "&#x28;"),
    ")": ("&#41;", "&#x29;"),
    ";": ("&#59;", "&#x3b;"),
    ":": ("&#58;", "&#x3a;"),
}
_WHITESPACE_TOKENS = ("\t", "\n", "%09", "\r\n", "%0b")
_BOUNDARY_CHARS = ("/", ";", "=", "<", ">", "(", " ")


def _percent_encode_once(text: str, encode_all_syntax: bool = True) -> str:
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if ch == "%":
            out.append("%25")
        elif encode_all_syntax and (ch in _SYNTAX_CHARS or code > 127):
            for byte in ch.encode("utf-8"):
                out.append(f"%{byte:02X}")
        else:
            out.append(ch)
    return "".join(out)


def url_encode_transform(text: str, rng: random.Random, passes: int = 2) -> str:
    """Apply double or triple URL percent-encoding to syntax/non-ASCII chars."""
    current = text
    effective_passes = max(1, passes)
    # First pass encodes syntax chars (and % itself on subsequent passes).
    current = _percent_encode_once(current, encode_all_syntax=True)
    for _ in range(effective_passes - 1):
        # On subsequent passes, encode '%' and a deterministic subset of markers.
        current = current.replace("%", "%25")
    return current


def triple_url_encode_transform(text: str, rng: random.Random) -> str:
    """Apply triple URL percent-encoding."""
    return url_encode_transform(text, rng, passes=3)


def unicode_fullwidth_transform(text: str, rng: random.Random, rate: float = 0.65) -> str:
    """Map ASCII printable chars (0x21..0x7E) to Unicode fullwidth (0xFF01..0xFF5E).

    Strictly reversible back to ASCII via ``unicodedata.normalize('NFKC', ...)``.
    """
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0x21 <= code <= 0x7E and (ch.isalpha() or ch in "<>/'\"();:=&|"):
            if rng.random() < rate:
                out.append(chr(code + 0xFEE0))
            else:
                out.append(ch)
        else:
            out.append(ch)
    return "".join(out)


def comment_split_transform(text: str, rng: random.Random) -> str:
    """Insert inline SQL/C-style ``/**/`` comments inside structural keywords."""

    def _repl(match: re.Match[str]) -> str:
        word = match.group(0)
        if len(word) < 4:
            return word
        split_at = rng.randint(2, len(word) - 2)
        return f"{word[:split_at]}/**/{word[split_at:]}"

    return _KEYWORD_RE.sub(_repl, text)


def case_randomize_transform(text: str, rng: random.Random) -> str:
    """Apply deterministic mixed-case randomization to alphabetic characters."""
    out: list[str] = []
    for ch in text:
        if ch.isalpha():
            out.append(ch.upper() if rng.random() < 0.5 else ch.lower())
        else:
            out.append(ch)
    return "".join(out)


def hex_charcode_transform(text: str, rng: random.Random, rate: float = 0.45) -> str:
    """Encode selected ASCII punctuation/alpha characters as percent-hex codes."""
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0x20 <= code <= 0x7E and ch != "%" and (ch in _SYNTAX_CHARS or ch.isalpha()):
            if rng.random() < rate:
                out.append(f"%{code:02x}")
            else:
                out.append(ch)
        else:
            out.append(ch)
    return "".join(out)


def whitespace_sub_transform(text: str, rng: random.Random) -> str:
    """Substitute ASCII spaces with tab, newline, %09, or inline comment tokens."""
    if " " not in text:
        return text
    out: list[str] = []
    for ch in text:
        if ch == " ":
            out.append(rng.choice(_WHITESPACE_TOKENS))
        else:
            out.append(ch)
    return "".join(out)


def null_byte_insert_transform(text: str, rng: random.Random) -> str:
    """Insert ``%00`` tokens at structural delimiter boundaries."""
    if not text:
        return text
    inserted = False
    out: list[str] = []
    for ch in text:
        out.append(ch)
        if ch in _BOUNDARY_CHARS and rng.random() < 0.45:
            out.append("%00")
            inserted = True
    if not inserted:
        mid = max(1, len(text) // 2)
        return f"{text[:mid]}%00{text[mid:]}"
    return "".join(out)


def html_entity_encode_transform(text: str, rng: random.Random, extra_rate: float = 0.25) -> str:
    """Encode HTML-sensitive characters (and optional alpha chars) as entities."""
    out: list[str] = []
    for ch in text:
        if ch in _HTML_ENTITY_MAP:
            out.append(rng.choice(_HTML_ENTITY_MAP[ch]))
        elif ch.isalpha() and ord(ch) < 128 and rng.random() < extra_rate:
            code = ord(ch)
            out.append(f"&#{code};" if rng.random() < 0.5 else f"&#x{code:x};")
        else:
            out.append(ch)
    return "".join(out)


TRANSFORM_REGISTRY: dict[str, TransformFn] = {
    "url_encode": url_encode_transform,
    "triple_url_encode": triple_url_encode_transform,
    "unicode_fullwidth": unicode_fullwidth_transform,
    "comment_split": comment_split_transform,
    "case_randomize": case_randomize_transform,
    "hex_charcode": hex_charcode_transform,
    "whitespace_sub": whitespace_sub_transform,
    "null_byte_insert": null_byte_insert_transform,
    "html_entity_encode": html_entity_encode_transform,
}
