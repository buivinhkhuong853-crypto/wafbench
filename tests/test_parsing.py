"""Tests for RFC-oriented HTTP parsing and canonicalization edge cases."""

from __future__ import annotations

from wafbench.parsing import HttpRequestParser, canonicalize_text, safe_url_decode
from wafbench.types import RawHttpRequest


def test_parse_raw_get_with_cookies_and_query(parser: HttpRequestParser) -> None:
    raw = (
        "GET /api/v1/items?q=hello%20world&page=2 HTTP/1.1\r\n"
        "Host: app.example.invalid\r\n"
        "Cookie: sid=abc123; prefs=compact\r\n"
        "X-Custom: one\r\n"
        "X-Custom: two\r\n\r\n"
    )
    parsed = parser.parse(raw)
    assert parsed.method == "GET"
    assert parsed.path == "/api/v1/items"
    assert parsed.query_params["q"] == ["hello world"]
    assert parsed.query_params["page"] == ["2"]
    assert parsed.cookies == {"sid": "abc123", "prefs": "compact"}
    assert parsed.headers["x-custom"] == "one, two"
    assert "METHOD:GET" in parsed.canonical_text
    assert "COOKIE:sid=abc123; prefs=compact" in parsed.canonical_text


def test_parse_post_json_lf_newlines(parser: HttpRequestParser) -> None:
    raw = (
        "POST /api/v1/orders HTTP/1.1\n"
        "Host: api.example.invalid\n"
        "Content-Type: application/json\n\n"
        '{"item":"widget","qty":3}'
    )
    parsed = parser.parse(raw)
    assert parsed.method == "POST"
    assert parsed.content_type == "application/json"
    assert '{"item":"widget","qty":3}' in parsed.body
    assert "CT:application/json" in parsed.canonical_text


def test_malformed_percent_encodings_do_not_crash(parser: HttpRequestParser) -> None:
    decoded, passes = safe_url_decode("bad=%ZZ&trunc=%2&ok=%2f", max_passes=3)
    assert "%ZZ" in decoded
    assert "%2" in decoded
    assert "ok=/" in decoded
    assert passes >= 1

    raw = "GET /search?x=%ZZ%2&y=%2520 HTTP/1.1\r\nHost: a.invalid\r\n\r\n"
    parsed = parser.parse(raw)
    assert parsed.path == "/search"
    assert "multi_encoded" in parsed.anomalies


def test_invalid_utf8_and_binary_bytes_safe(parser: HttpRequestParser) -> None:
    payload = b"GET /bin?a=\xff\xfe\x00 HTTP/1.1\r\nHost: test.invalid\r\n\r\n\x80\x81"
    parsed = parser.parse(payload)
    assert "invalid_utf8" in parsed.anomalies
    assert "null_byte_present" in parsed.anomalies


def test_empty_and_malformed_request_lines(parser: HttpRequestParser) -> None:
    empty = parser.parse("")
    assert "empty_request" in empty.anomalies

    weird = parser.parse("GARBAGE_NO_SPACES")
    assert "malformed_request_line" in weird.anomalies

    no_ver = parser.parse("GET /ping?a=1\nHost: a.invalid\n\n")
    assert "missing_http_version" in no_ver.anomalies
    assert no_ver.path == "/ping"


def test_canonicalization_telemetry_flags() -> None:
    # Fullwidth unicode + HTML entities + null byte + double encoding.
    fw = canonicalize_text("ＵＮＩＯＮ", deep=False)
    assert fw.unicode_changed is True

    ent = canonicalize_text("&#60;script&#62;", deep=False)
    assert ent.html_entity_changed is True

    dbl = canonicalize_text("%2527%2520OR%25201%253D1", deep=False)
    assert dbl.url_decode_passes >= 2

    deep = canonicalize_text("%2527%00&#x20;ＵＮ/**/ＩＯＮ", deep=True)
    assert deep.null_byte_count >= 1
    assert "UNION" in deep.text


def test_structured_raw_request_round_trip(parser: HttpRequestParser) -> None:
    req = RawHttpRequest(
        method="PUT",
        path="/workspace/1/label",
        query="dry_run=1",
        headers={"Host": "app.example.invalid", "Content-Type": "application/json"},
        body='{"name":"alpha"}',
    )
    parsed = parser.parse(req)
    assert parsed.method == "PUT"
    assert parsed.path == "/workspace/1/label"
    assert parsed.query_params["dry_run"] == ["1"]
