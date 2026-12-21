"""RFC-oriented HTTP/1.1 request parser and safe canonicalizer."""

from __future__ import annotations

import re
import urllib.parse
from typing import Any

from wafbench.parsing.canonicalizer import canonicalize_text
from wafbench.types import ParsedHttpRequest, RawHttpRequest

_REQUEST_LINE_RE = re.compile(r"^([A-Za-z!#$%&'*+\-.^_`|~]+)\s+(\S+)(?:\s+(HTTP/\d\.\d))?$")
_IMPORTANT_HEADERS = (
    "host",
    "user-agent",
    "referer",
    "x-forwarded-for",
    "x-forwarded-host",
    "x-original-url",
    "x-rewrite-url",
    "content-type",
    "accept",
)


class HttpRequestParser:
    """Parse raw or structured HTTP requests into canonical representations.

    Designed to behave safely as an edge inspection parser: never raises on
    malformed request lines, invalid UTF-8 bytes, truncated frames, or bad
    percent-encoding sequences.
    """

    def __init__(self, max_length: int = 4096, deep_canonicalize: bool = False) -> None:
        self.max_length = max_length
        self.deep_canonicalize = deep_canonicalize

    def parse(self, raw: str | bytes | dict[str, Any] | RawHttpRequest) -> ParsedHttpRequest:
        """Parse an HTTP request into a ``ParsedHttpRequest``."""
        anomalies: list[str] = []

        if isinstance(raw, RawHttpRequest):
            req = raw
            raw_text = req.to_wire_text()
        elif isinstance(raw, dict):
            req = RawHttpRequest.model_validate(raw)
            raw_text = req.to_wire_text()
        else:
            if isinstance(raw, bytes):
                try:
                    raw_text = raw.decode("utf-8")
                except UnicodeDecodeError:
                    raw_text = raw.decode("utf-8", errors="replace")
                    anomalies.append("invalid_utf8")
            else:
                raw_text = str(raw)
            req, line_anomalies = self._parse_wire_text(raw_text)
            anomalies.extend(line_anomalies)

        if len(raw_text) > self.max_length:
            anomalies.append("oversized_request")

        headers_lower = {k.strip().lower(): v.strip() for k, v in req.headers.items()}
        content_type = headers_lower.get("content-type", "")
        cookies = self._parse_cookies(headers_lower.get("cookie", ""))

        # Canonicalize path, query, cookies, headers, and body.
        path_res = canonicalize_text(req.path, deep=self.deep_canonicalize)
        query_res = canonicalize_text(req.query, deep=self.deep_canonicalize)
        body_res = canonicalize_text(req.body, deep=self.deep_canonicalize)

        # Parse query parameters safely (preserving blank values).
        try:
            query_params = urllib.parse.parse_qs(
                query_res.text,
                keep_blank_values=True,
                errors="replace",
            )
        except Exception:
            query_params = {}
            anomalies.append("malformed_query")

        # Aggregate anomaly telemetry from canonicalization passes.
        results = [path_res, query_res, body_res]
        cookie_text = "; ".join(f"{k}={v}" for k, v in cookies.items())
        cookie_res = canonicalize_text(cookie_text, deep=self.deep_canonicalize)
        results.append(cookie_res)

        selected_headers: dict[str, str] = {}
        for h_name in _IMPORTANT_HEADERS:
            if h_name in headers_lower:
                h_res = canonicalize_text(headers_lower[h_name], deep=self.deep_canonicalize)
                selected_headers[h_name] = h_res.text
                results.append(h_res)

        if any(r.null_byte_count > 0 for r in results) or "\x00" in raw_text:
            anomalies.append("null_byte_present")
        if any(r.url_decode_passes >= 2 for r in results):
            anomalies.append("multi_encoded")
        if any(r.unicode_changed for r in results):
            anomalies.append("unicode_shift")
        if any(r.html_entity_changed for r in results):
            anomalies.append("html_entity_encoded")
        if any(r.surrogates_stripped > 0 for r in results):
            anomalies.append("surrogate_stripped")

        # Deduplicate anomalies while keeping order.
        seen: set[str] = set()
        unique_anomalies: list[str] = []
        for flag in anomalies:
            if flag not in seen:
                seen.add(flag)
                unique_anomalies.append(flag)

        canonical_text = self._build_canonical_text(
            method=req.method.upper(),
            path=path_res.text,
            query=query_res.text,
            cookies=cookie_res.text,
            content_type=content_type,
            headers=selected_headers,
            body=body_res.text,
        )

        if len(canonical_text) > self.max_length:
            canonical_text = canonical_text[: self.max_length]

        return ParsedHttpRequest(
            method=req.method.upper(),
            path=path_res.text,
            raw_query=req.query,
            query_params=query_params,
            http_version=req.http_version,
            headers=headers_lower,
            cookies=cookies,
            content_type=content_type,
            body=body_res.text,
            raw_text=raw_text[: self.max_length],
            canonical_text=canonical_text,
            anomalies=unique_anomalies,
        )

    def _parse_wire_text(self, text: str) -> tuple[RawHttpRequest, list[str]]:
        anomalies: list[str] = []
        if not text or not text.strip():
            anomalies.append("empty_request")
            return RawHttpRequest(), anomalies

        # Support both CRLF and LF header/body separation.
        if "\r\n\r\n" in text:
            head, body = text.split("\r\n\r\n", 1)
        elif "\n\n" in text:
            head, body = text.split("\n\n", 1)
        else:
            head, body = text, ""

        lines = head.replace("\r\n", "\n").split("\n")
        request_line = lines[0].strip() if lines else ""
        match = _REQUEST_LINE_RE.match(request_line)

        if match:
            method = match.group(1).upper()
            target = match.group(2)
            http_version = match.group(3) or "HTTP/1.1"
            if match.group(3) is None:
                anomalies.append("missing_http_version")
        else:
            anomalies.append("malformed_request_line")
            space_match = re.match(
                r"^([A-Za-z!#$%&'*+\-.^_`|~]+)\s+(.+?)\s+(HTTP/\d\.\d)$",
                request_line,
            )
            if space_match:
                method = space_match.group(1).upper()
                target = space_match.group(2)
                http_version = space_match.group(3)
                anomalies.append("unencoded_space_in_target")
            else:
                parts = request_line.split(None, 1)
                method = parts[0].upper() if parts else "GET"
                target = parts[1] if len(parts) > 1 else (request_line or "/")
                http_version = "HTTP/1.1"

        # Handle absolute-URI targets gracefully.
        if target.startswith(("http://", "https://")):
            parsed_url = urllib.parse.urlsplit(target)
            path = parsed_url.path or "/"
            query = parsed_url.query
        elif "?" in target:
            path, query = target.split("?", 1)
        else:
            path, query = target, ""

        # Strip URL fragment if present in malformed wire request.
        if "#" in query:
            query = query.split("#", 1)[0]
            anomalies.append("fragment_in_request_target")

        headers: dict[str, str] = {}
        for line in lines[1:]:
            if not line.strip():
                continue
            if ":" not in line:
                anomalies.append("malformed_header")
                continue
            name, value = line.split(":", 1)
            key = name.strip().lower()
            val = value.strip()
            if not key:
                anomalies.append("malformed_header")
                continue
            if key in headers:
                # RFC 9110 Section 5.3: combine duplicate field lines with comma.
                headers[key] = f"{headers[key]}, {val}"
            else:
                headers[key] = val

        return (
            RawHttpRequest(
                method=method,
                path=path or "/",
                query=query,
                http_version=http_version,
                headers=headers,
                body=body,
            ),
            anomalies,
        )

    @staticmethod
    def _parse_cookies(cookie_header: str) -> dict[str, str]:
        cookies: dict[str, str] = {}
        if not cookie_header:
            return cookies
        for pair in cookie_header.split(";"):
            token = pair.strip()
            if not token:
                continue
            if "=" in token:
                name, value = token.split("=", 1)
                key = name.strip()
                if key:
                    cookies[key] = value.strip()
            else:
                cookies[token] = ""
        return cookies

    @staticmethod
    def _build_canonical_text(
        *,
        method: str,
        path: str,
        query: str,
        cookies: str,
        content_type: str,
        headers: dict[str, str],
        body: str,
    ) -> str:
        parts = [f"METHOD:{method}", f"PATH:{path}"]
        if query:
            parts.append(f"QUERY:{query}")
        if body:
            parts.append(f"BODY:{body}")
        if cookies:
            parts.append(f"COOKIE:{cookies}")
        if content_type:
            parts.append(f"CT:{content_type}")
        for key in _IMPORTANT_HEADERS:
            if key != "content-type" and key in headers:
                parts.append(f"HDR:{key}={headers[key]}")
        return " | ".join(parts)
