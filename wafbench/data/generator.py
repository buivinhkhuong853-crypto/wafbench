"""Deterministic zero-leakage synthetic HTTP benchmark corpus generator.

All synthetic attack templates use strictly inert, defanged structural
placeholders (dummy identifiers like ``bench_tbl``, RFC 5737 test-net IPs
``192.0.2.x`` / ``198.51.100.x`` / ``203.0.113.x``, ``.invalid`` domains,
dummy sandbox paths ``../sandbox_fixture/item.txt``, and no-op command tokens
like ``bench_noop``).
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from wafbench.data.loaders import save_jsonl
from wafbench.types import ATTACK_CLASSES, LABEL_TO_ID, RawHttpRequest, Sample, SplitName

RenderFn = Callable[[random.Random], RawHttpRequest]


@dataclass(frozen=True)
class TemplateSpec:
    """Single HTTP request template pinned exclusively to one split."""

    template_id: str
    family: str
    split_group: Literal["train", "val", "test"]
    render: RenderFn


# Shared inert vocabulary pools for template randomization.
_WORDS = (
    "alpha",
    "bravo",
    "catalog",
    "delta",
    "filter",
    "gamma",
    "invoice",
    "journal",
    "ledger",
    "metrics",
    "orders",
    "profile",
    "report",
    "search",
    "summary",
    "widgets",
)
_HARD_NEG_PHRASES = (
    "how to select the best union plan",
    "script writing tips for beginners",
    "update file path in project settings",
    "order by date descending tutorial",
    "see docs at https://docs.example.com/guide",
    "compare value a = b and c > d",
    "pipe organ concert schedule 2026",
    "drop down menu alignment notes",
)
_USER_AGENTS = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    "Mozilla/5.0 (X11; Linux x86_64)",
    "wafbench-client/1.0",
    "curl/8.6.0",
)
_HOSTS = ("app.example.invalid", "api.example.invalid", "portal.example.invalid")
_RFC5737_IPS = (
    "192.0.2.10",
    "192.0.2.25",
    "198.51.100.14",
    "198.51.100.42",
    "203.0.113.7",
    "203.0.113.99",
)
_INVALID_DOMAINS = (
    "svc-a.invalid",
    "internal-api.invalid",
    "loopback.invalid",
    "gw-local.invalid",
    "metrics-int.invalid",
)
_DUMMY_TABLES = ("bench_tbl", "sample_items", "demo_records", "fixture_rows")
_DUMMY_COLS = ("bench_col", "item_code", "entry_key", "label_id")
_SANDBOX_FILES = ("item.txt", "sample.cfg", "notes.dat", "fixture.log", "manifest.json")
_NOOP_CMDS = ("bench_noop", "bench_echo", "bench_check", "bench_probe_stub")


def _hdrs(
    rng: random.Random, *, ct: str | None = None, cookie: str | None = None
) -> dict[str, str]:
    headers = {
        "Host": rng.choice(_HOSTS),
        "User-Agent": rng.choice(_USER_AGENTS),
        "Accept": "application/json",
    }
    if ct:
        headers["Content-Type"] = ct
    if cookie:
        headers["Cookie"] = cookie
    return headers


def _rand_token(rng: random.Random) -> str:
    return f"{rng.choice(_WORDS)}_{rng.randint(10, 9999)}"


def _build_templates() -> list[TemplateSpec]:
    templates: list[TemplateSpec] = []

    # ------------------------------------------------------------------
    # BENIGN (including realistic hard negatives)
    # ------------------------------------------------------------------
    templates.extend(
        [
            # train (8)
            TemplateSpec(
                "benign_tr_search",
                "benign",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path=f"/api/v1/{r.choice(['items', 'products', 'articles'])}",
                    query=(
                        f"q={r.choice(_WORDS)}&page={r.randint(1, 20)}"
                        f"&limit={r.choice([10, 20, 50])}"
                    ),
                    headers=_hdrs(r, cookie=f"sid=tok_{r.randint(1000, 9999)}"),
                ),
            ),
            TemplateSpec(
                "benign_tr_json_post",
                "benign",
                "train",
                lambda r: RawHttpRequest(
                    method="POST",
                    path=f"/api/v1/{r.choice(['orders', 'notes', 'feedback'])}",
                    headers=_hdrs(r, ct="application/json"),
                    body=json.dumps(
                        {
                            "title": f"{r.choice(_WORDS)}-{r.randint(1, 500)}",
                            "count": r.randint(1, 100),
                            "active": r.choice([True, False]),
                        }
                    ),
                ),
            ),
            TemplateSpec(
                "benign_tr_form_post",
                "benign",
                "train",
                lambda r: RawHttpRequest(
                    method="POST",
                    path="/settings/preferences",
                    headers=_hdrs(r, ct="application/x-www-form-urlencoded"),
                    body=(
                        f"theme={r.choice(['light', 'dark'])}"
                        f"&lang={r.choice(['en', 'vi', 'de'])}&tz=UTC+{r.randint(0, 9)}"
                    ),
                ),
            ),
            TemplateSpec(
                "benign_tr_hard_neg",
                "benign",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/docs/search",
                    query=f"term={r.choice(_HARD_NEG_PHRASES)}&section={r.randint(1, 12)}",
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "benign_tr_static",
                "benign",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path=(
                        f"/static/{r.choice(['css', 'js', 'img'])}"
                        f"/{r.choice(_WORDS)}.{r.choice(['css', 'js', 'png'])}"
                    ),
                    query=f"v={r.randint(1, 9)}.{r.randint(0, 15)}",
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "benign_tr_profile",
                "benign",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path=f"/users/{r.randint(100, 99999)}/profile",
                    query="include=summary&fmt=json",
                    headers=_hdrs(r, cookie=f"prefs=compact; nonce={r.randint(1000, 9999)}"),
                ),
            ),
            TemplateSpec(
                "benign_tr_webhook_info",
                "benign",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/integrations/list",
                    query=f"provider={r.choice(['slack', 'email', 'pager'])}&env=prod",
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "benign_tr_analytics",
                "benign",
                "train",
                lambda r: RawHttpRequest(
                    method="POST",
                    path="/events/track",
                    headers=_hdrs(r, ct="application/json"),
                    body=json.dumps(
                        {
                            "event": f"click_{r.choice(_WORDS)}",
                            "ts": r.randint(1700000000, 1790000000),
                        }
                    ),
                ),
            ),
            # val (3)
            TemplateSpec(
                "benign_val_catalog",
                "benign",
                "val",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/catalog/browse",
                    query=f"category={r.choice(_WORDS)}&sort=asc&offset={r.randint(0, 200)}",
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "benign_val_hard_neg",
                "benign",
                "val",
                lambda r: RawHttpRequest(
                    method="POST",
                    path="/blog/draft",
                    headers=_hdrs(r, ct="application/json"),
                    body=json.dumps(
                        {"summary": r.choice(_HARD_NEG_PHRASES), "author": _rand_token(r)}
                    ),
                ),
            ),
            TemplateSpec(
                "benign_val_health",
                "benign",
                "val",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/status/summary",
                    query=f"region={r.choice(['us-east', 'eu-west', 'ap-se'])}&detail=short",
                    headers=_hdrs(r),
                ),
            ),
            # test (4)
            TemplateSpec(
                "benign_te_graphql_like",
                "benign",
                "test",
                lambda r: RawHttpRequest(
                    method="POST",
                    path="/api/v2/report",
                    headers=_hdrs(r, ct="application/json"),
                    body=json.dumps(
                        {
                            "module": r.choice(_WORDS),
                            "quarter": f"Q{r.randint(1, 4)}",
                            "year": r.randint(2022, 2026),
                        }
                    ),
                ),
            ),
            TemplateSpec(
                "benign_te_download_meta",
                "benign",
                "test",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/archive/export",
                    query=f"format={r.choice(['csv', 'json'])}&range=last_{r.randint(7, 30)}d",
                    headers=_hdrs(r, cookie=f"session=usr_{r.randint(10000, 99999)}"),
                ),
            ),
            TemplateSpec(
                "benign_te_hard_neg_query",
                "benign",
                "test",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/kb/lookup",
                    query=f"article={r.choice(_HARD_NEG_PHRASES)}&lang=en",
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "benign_te_put_update",
                "benign",
                "test",
                lambda r: RawHttpRequest(
                    method="PUT",
                    path=f"/workspace/{r.randint(1, 999)}/label",
                    headers=_hdrs(r, ct="application/x-www-form-urlencoded"),
                    body=f"name={r.choice(_WORDS)}&priority={r.randint(1, 5)}",
                ),
            ),
        ]
    )

    # ------------------------------------------------------------------
    # SQLi (strictly inert dummy identifiers)
    # ------------------------------------------------------------------
    templates.extend(
        [
            # train (6)
            TemplateSpec(
                "sqli_tr_or_tautology",
                "sqli",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/api/v1/items",
                    query=f"id={r.randint(1, 99)}' OR {r.randint(1, 9)}={r.randint(1, 9)} -- ",
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "sqli_tr_union_select",
                "sqli",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/api/v1/search",
                    query=(
                        f"q={r.choice(_WORDS)}' UNION SELECT {r.choice(_DUMMY_COLS)}, "
                        f"null FROM {r.choice(_DUMMY_TABLES)} -- "
                    ),
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "sqli_tr_and_subquery",
                "sqli",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/catalog/item",
                    query=(
                        f"code={r.randint(10, 99)}' AND "
                        f"(SELECT count(*) FROM {r.choice(_DUMMY_TABLES)})>{r.randint(0, 5)} -- "
                    ),
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "sqli_tr_form_login",
                "sqli",
                "train",
                lambda r: RawHttpRequest(
                    method="POST",
                    path="/auth/check",
                    headers=_hdrs(r, ct="application/x-www-form-urlencoded"),
                    body=f"user=bench_{r.randint(1, 50)}' OR 'a'='a&mode=demo",
                ),
            ),
            TemplateSpec(
                "sqli_tr_order_by",
                "sqli",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/reports/list",
                    query=f"sort={r.choice(_WORDS)} ORDER BY {r.randint(1, 8)} -- ",
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "sqli_tr_having_group",
                "sqli",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/metrics/filter",
                    query=f"tag={r.choice(_WORDS)}' HAVING 1=1 -- ",
                    headers=_hdrs(r),
                ),
            ),
            # val (2)
            TemplateSpec(
                "sqli_val_json_union",
                "sqli",
                "val",
                lambda r: RawHttpRequest(
                    method="POST",
                    path="/api/v1/query",
                    headers=_hdrs(r, ct="application/json"),
                    body=json.dumps(
                        {
                            "filter": (
                                f"x' UNION ALL SELECT {r.choice(_DUMMY_COLS)} "
                                f"FROM {r.choice(_DUMMY_TABLES)} -- "
                            )
                        }
                    ),
                ),
            ),
            TemplateSpec(
                "sqli_val_cookie_tautology",
                "sqli",
                "val",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/account/view",
                    headers=_hdrs(r, cookie=f"ref={r.randint(1, 50)}' OR 1=1 -- "),
                ),
            ),
            # test (3)
            TemplateSpec(
                "sqli_te_json_nested",
                "sqli",
                "test",
                lambda r: RawHttpRequest(
                    method="POST",
                    path="/api/v2/lookup",
                    headers=_hdrs(r, ct="application/json"),
                    body=json.dumps(
                        {
                            "key": (
                                f"{r.choice(_WORDS)}' AND 1=1 UNION SELECT "
                                f"{r.choice(_DUMMY_COLS)} FROM {r.choice(_DUMMY_TABLES)}# "
                            ),
                            "limit": 5,
                        }
                    ),
                ),
            ),
            TemplateSpec(
                "sqli_te_case_when",
                "sqli",
                "test",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/inventory/detail",
                    query=f"sku={r.randint(10, 99)}' AND CASE WHEN (1=1) THEN 1 ELSE 0 END=1 -- ",
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "sqli_te_header_inj",
                "sqli",
                "test",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/portal/summary",
                    headers={
                        **_hdrs(r),
                        "Referer": (
                            f"https://app.example.invalid/?id=1' UNION SELECT "
                            f"{r.choice(_DUMMY_COLS)} FROM {r.choice(_DUMMY_TABLES)} -- "
                        ),
                    },
                ),
            ),
        ]
    )

    # ------------------------------------------------------------------
    # XSS (strictly inert non-exfiltrating markup placeholders)
    # ------------------------------------------------------------------
    templates.extend(
        [
            # train (6)
            TemplateSpec(
                "xss_tr_script_stub",
                "xss",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/search",
                    query=f"q=<script>bench_mark({r.randint(1, 99)})</script>",
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "xss_tr_img_onerror",
                "xss",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/comments/preview",
                    query=f"text=<img src=x onerror=bench_noop({r.randint(1, 99)})>",
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "xss_tr_svg_onload",
                "xss",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/profile/bio",
                    query=f"bio=<svg onload=alert({r.randint(1, 99)})>",
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "xss_tr_js_uri",
                "xss",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/redirect/preview",
                    query=f"next=javascript:bench_noop({r.randint(1, 50)})",
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "xss_tr_form_body",
                "xss",
                "train",
                lambda r: RawHttpRequest(
                    method="POST",
                    path="/notes/save",
                    headers=_hdrs(r, ct="application/x-www-form-urlencoded"),
                    body=(
                        f'body="><script>alert({r.randint(1, 99)})</script>&tag={r.choice(_WORDS)}'
                    ),
                ),
            ),
            TemplateSpec(
                "xss_tr_iframe_stub",
                "xss",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/embed/render",
                    query=f"html=<iframe src=javascript:noop({r.randint(1, 9)})></iframe>",
                    headers=_hdrs(r),
                ),
            ),
            # val (2)
            TemplateSpec(
                "xss_val_json_body_tag",
                "xss",
                "val",
                lambda r: RawHttpRequest(
                    method="POST",
                    path="/api/v1/comment",
                    headers=_hdrs(r, ct="application/json"),
                    body=json.dumps(
                        {"message": f"<body onload=bench_noop({r.randint(1, 50)})>hello</body>"}
                    ),
                ),
            ),
            TemplateSpec(
                "xss_val_input_onfocus",
                "xss",
                "val",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/ui/echo",
                    query=f'label=" autofocus onfocus=alert({r.randint(1, 99)}) "',
                    headers=_hdrs(r),
                ),
            ),
            # test (3)
            TemplateSpec(
                "xss_te_json_svg_nested",
                "xss",
                "test",
                lambda r: RawHttpRequest(
                    method="POST",
                    path="/api/v2/tickets",
                    headers=_hdrs(r, ct="application/json"),
                    body=json.dumps(
                        {
                            "note": f"<svg/onload=bench_mark({r.randint(1, 99)})>",
                            "category": r.choice(_WORDS),
                        }
                    ),
                ),
            ),
            TemplateSpec(
                "xss_te_details_ontoggle",
                "xss",
                "test",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/help/preview",
                    query=f"content=<details open ontoggle=bench_noop({r.randint(1, 99)})>",
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "xss_te_referer_markup",
                "xss",
                "test",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/docs/render",
                    headers={
                        **_hdrs(r),
                        "Referer": (
                            "https://app.example.invalid/"
                            f"?msg=<script>noop({r.randint(1, 99)})</script>"
                        ),
                    },
                ),
            ),
        ]
    )

    # ------------------------------------------------------------------
    # SSRF (strictly RFC 5737 test-net IPs and .invalid domains)
    # ------------------------------------------------------------------
    templates.extend(
        [
            # train (6)
            TemplateSpec(
                "ssrf_tr_rfc5737_url",
                "ssrf",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/api/v1/fetch",
                    query=(
                        f"url=http://{r.choice(_RFC5737_IPS)}:"
                        f"{r.choice([80, 8080, 9000])}/internal/status"
                    ),
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "ssrf_tr_invalid_internal",
                "ssrf",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/proxy/check",
                    query=f"target=http://{r.choice(_INVALID_DOMAINS)}/admin/health",
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "ssrf_tr_post_webhook",
                "ssrf",
                "train",
                lambda r: RawHttpRequest(
                    method="POST",
                    path="/webhooks/test",
                    headers=_hdrs(r, ct="application/json"),
                    body=json.dumps(
                        {
                            "callback": (
                                f"http://{r.choice(_RFC5737_IPS)}/api/internal/{r.choice(_WORDS)}"
                            )
                        }
                    ),
                ),
            ),
            TemplateSpec(
                "ssrf_tr_file_scheme",
                "ssrf",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/preview/load",
                    query=f"src=file:///sandbox_fixture/{r.choice(_SANDBOX_FILES)}",
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "ssrf_tr_gopher_scheme",
                "ssrf",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/integrations/ping",
                    query=f"endpoint=gopher://{r.choice(_RFC5737_IPS)}:6379/_PING",
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "ssrf_tr_form_redirect",
                "ssrf",
                "train",
                lambda r: RawHttpRequest(
                    method="POST",
                    path="/import/remote",
                    headers=_hdrs(r, ct="application/x-www-form-urlencoded"),
                    body=f"source=http://127.0.0.1:{r.choice([8080, 9090])}/internal/metrics",
                ),
            ),
            # val (2)
            TemplateSpec(
                "ssrf_val_json_localhost",
                "ssrf",
                "val",
                lambda r: RawHttpRequest(
                    method="POST",
                    path="/api/v1/render-url",
                    headers=_hdrs(r, ct="application/json"),
                    body=json.dumps(
                        {"fetch_url": f"http://localhost:{r.choice([5000, 8000])}/internal/info"}
                    ),
                ),
            ),
            TemplateSpec(
                "ssrf_val_dict_scheme",
                "ssrf",
                "val",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/proxy/fetch",
                    query=f"uri=dict://{r.choice(_RFC5737_IPS)}:11211/stat",
                    headers=_hdrs(r),
                ),
            ),
            # test (3)
            TemplateSpec(
                "ssrf_te_ipv6_loopback",
                "ssrf",
                "test",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/media/proxy",
                    query=f"href=http://[::1]:{r.choice([8080, 8443])}/internal/{r.choice(_WORDS)}",
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "ssrf_te_json_chain",
                "ssrf",
                "test",
                lambda r: RawHttpRequest(
                    method="POST",
                    path="/api/v2/ingest",
                    headers=_hdrs(r, ct="application/json"),
                    body=json.dumps(
                        {
                            "remote": f"http://{r.choice(_INVALID_DOMAINS)}:8081/internal/diag",
                            "timeout": 3,
                        }
                    ),
                ),
            ),
            TemplateSpec(
                "ssrf_te_forwarded_host",
                "ssrf",
                "test",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/internal/proxy",
                    headers={
                        **_hdrs(r),
                        "X-Forwarded-Host": f"{r.choice(_RFC5737_IPS)}:8080",
                        "Referer": f"http://{r.choice(_INVALID_DOMAINS)}/admin",
                    },
                ),
            ),
        ]
    )

    # ------------------------------------------------------------------
    # Path Traversal (strictly dummy relative sandbox paths)
    # ------------------------------------------------------------------
    templates.extend(
        [
            # train (6)
            TemplateSpec(
                "pt_tr_dotdot_query",
                "path_traversal",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/files/download",
                    query=f"file=../../../sandbox_fixture/{r.choice(_SANDBOX_FILES)}",
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "pt_tr_dotdot_path",
                "path_traversal",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path=f"/static/../../fixture_dir/{r.choice(_SANDBOX_FILES)}",
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "pt_tr_backslash",
                "path_traversal",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/assets/read",
                    query=f"name=..\\..\\sandbox_fixture\\{r.choice(_SANDBOX_FILES)}",
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "pt_tr_encoded_slash",
                "path_traversal",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/docs/open",
                    query=f"path=..%2f..%2fsandbox_fixture%2f{r.choice(_SANDBOX_FILES)}",
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "pt_tr_post_form",
                "path_traversal",
                "train",
                lambda r: RawHttpRequest(
                    method="POST",
                    path="/templates/load",
                    headers=_hdrs(r, ct="application/x-www-form-urlencoded"),
                    body=f"tpl=../../../../sandbox_fixture/{r.choice(_SANDBOX_FILES)}",
                ),
            ),
            TemplateSpec(
                "pt_tr_nested_dotdot",
                "path_traversal",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/reports/fetch",
                    query=f"doc=....//....//sandbox_fixture/{r.choice(_SANDBOX_FILES)}",
                    headers=_hdrs(r),
                ),
            ),
            # val (2)
            TemplateSpec(
                "pt_val_json_body",
                "path_traversal",
                "val",
                lambda r: RawHttpRequest(
                    method="POST",
                    path="/api/v1/export",
                    headers=_hdrs(r, ct="application/json"),
                    body=json.dumps(
                        {"target_file": f"../../sandbox_fixture/{r.choice(_SANDBOX_FILES)}"}
                    ),
                ),
            ),
            TemplateSpec(
                "pt_val_cookie_path",
                "path_traversal",
                "val",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/locale/strings",
                    headers=_hdrs(
                        r, cookie=f"lang=../../../sandbox_fixture/{r.choice(_SANDBOX_FILES)}"
                    ),
                ),
            ),
            # test (3)
            TemplateSpec(
                "pt_te_json_backslash",
                "path_traversal",
                "test",
                lambda r: RawHttpRequest(
                    method="POST",
                    path="/api/v2/attachments",
                    headers=_hdrs(r, ct="application/json"),
                    body=json.dumps(
                        {"filepath": f"..\\..\\..\\fixture_dir\\{r.choice(_SANDBOX_FILES)}"}
                    ),
                ),
            ),
            TemplateSpec(
                "pt_te_mixed_sep",
                "path_traversal",
                "test",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/viewer/raw",
                    query=f"resource=..%2f..\\sandbox_fixture/../{r.choice(_SANDBOX_FILES)}",
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "pt_te_header_path",
                "path_traversal",
                "test",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/content/view",
                    headers={
                        **_hdrs(r),
                        "X-Original-Url": (
                            f"/static/../../../sandbox_fixture/{r.choice(_SANDBOX_FILES)}"
                        ),
                    },
                ),
            ),
        ]
    )

    # ------------------------------------------------------------------
    # Command Injection (strictly inert no-op bench placeholders)
    # ------------------------------------------------------------------
    templates.extend(
        [
            # train (6)
            TemplateSpec(
                "cmdi_tr_semicolon",
                "cmdi",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/tools/ping",
                    query=f"host=192.0.2.{r.randint(1, 250)}; {r.choice(_NOOP_CMDS)} --probe",
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "cmdi_tr_pipe",
                "cmdi",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/diag/lookup",
                    query=f"domain={r.choice(_INVALID_DOMAINS)} | {r.choice(_NOOP_CMDS)} test",
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "cmdi_tr_subshell",
                "cmdi",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/utils/format",
                    query=f"name={r.choice(_WORDS)}$({r.choice(_NOOP_CMDS)} --check)",
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "cmdi_tr_and_chain",
                "cmdi",
                "train",
                lambda r: RawHttpRequest(
                    method="POST",
                    path="/ops/verify",
                    headers=_hdrs(r, ct="application/x-www-form-urlencoded"),
                    body=f"target={r.choice(_WORDS)} && {r.choice(_NOOP_CMDS)} --version",
                ),
            ),
            TemplateSpec(
                "cmdi_tr_backtick",
                "cmdi",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/search/archive",
                    query=f"label=`{r.choice(_NOOP_CMDS)}`",
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "cmdi_tr_or_chain",
                "cmdi",
                "train",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/network/check",
                    query=f"ip=198.51.100.{r.randint(1, 250)} || {r.choice(_NOOP_CMDS)} 1",
                    headers=_hdrs(r),
                ),
            ),
            # val (2)
            TemplateSpec(
                "cmdi_val_json_subshell",
                "cmdi",
                "val",
                lambda r: RawHttpRequest(
                    method="POST",
                    path="/api/v1/diag",
                    headers=_hdrs(r, ct="application/json"),
                    body=json.dumps(
                        {"arg": f"{r.choice(_WORDS)}; $({r.choice(_NOOP_CMDS)} --stub)"}
                    ),
                ),
            ),
            TemplateSpec(
                "cmdi_val_header_cmd",
                "cmdi",
                "val",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/health/ext",
                    headers={
                        **_hdrs(r),
                        "User-Agent": f"wafbench; {r.choice(_NOOP_CMDS)} --probe",
                    },
                ),
            ),
            # test (3)
            TemplateSpec(
                "cmdi_te_json_pipe",
                "cmdi",
                "test",
                lambda r: RawHttpRequest(
                    method="POST",
                    path="/api/v2/runner",
                    headers=_hdrs(r, ct="application/json"),
                    body=json.dumps(
                        {
                            "host": f"svc.invalid | {r.choice(_NOOP_CMDS)} --dry-run",
                            "count": r.randint(1, 3),
                        }
                    ),
                ),
            ),
            TemplateSpec(
                "cmdi_te_newline_sep",
                "cmdi",
                "test",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/ops/check",
                    query=f"node={r.choice(_WORDS)}%0a{r.choice(_NOOP_CMDS)} --probe",
                    headers=_hdrs(r),
                ),
            ),
            TemplateSpec(
                "cmdi_te_cookie_backtick",
                "cmdi",
                "test",
                lambda r: RawHttpRequest(
                    method="GET",
                    path="/panel/info",
                    headers=_hdrs(r, cookie=f"diag=`{r.choice(_NOOP_CMDS)} --stub`"),
                ),
            ),
        ]
    )

    return templates


def assert_zero_template_leakage(
    train: list[Sample],
    val: list[Sample],
    test: list[Sample],
) -> None:
    """Assert disjoint ``template_id`` and exact wire HTTP text across all splits."""
    splits: dict[str, list[Sample]] = {"train": train, "val": val, "test": test}
    template_sets = {name: {s.template_id for s in items} for name, items in splits.items()}
    wire_sets = {name: {s.request.to_wire_text() for s in items} for name, items in splits.items()}

    pairs = (("train", "val"), ("train", "test"), ("val", "test"))
    for a, b in pairs:
        tid_overlap = template_sets[a] & template_sets[b]
        if tid_overlap:
            raise ValueError(
                f"Template leakage detected between {a} and {b}: {sorted(tid_overlap)[:5]}"
            )
        wire_overlap = wire_sets[a] & wire_sets[b]
        if wire_overlap:
            raise ValueError(
                f"Exact request leakage detected between {a} and {b}: "
                f"{len(wire_overlap)} duplicate requests"
            )


def _generate_split(
    split_name: SplitName,
    total_size: int,
    benign_ratio: float,
    templates_by_family: dict[str, list[TemplateSpec]],
    rng: random.Random,
    seen_wires: set[str],
) -> list[Sample]:
    n_benign = round(total_size * benign_ratio)
    n_attack_total = max(0, total_size - n_benign)
    per_attack = n_attack_total // len(ATTACK_CLASSES)
    remainder = n_attack_total % len(ATTACK_CLASSES)

    counts: dict[str, int] = {"benign": n_benign}
    for idx, family in enumerate(ATTACK_CLASSES):
        counts[family] = per_attack + (1 if idx < remainder else 0)

    samples: list[Sample] = []
    for family, target_count in counts.items():
        pool = templates_by_family[family]
        if not pool:
            raise ValueError(f"No templates defined for family={family}, split={split_name}")

        created = 0
        attempts = 0
        max_attempts = max(target_count * 12, 100)
        while created < target_count and attempts < max_attempts:
            spec = pool[created % len(pool)] if attempts < target_count else rng.choice(pool)
            req = spec.render(rng)
            wire = req.to_wire_text()
            attempts += 1
            if wire in seen_wires:
                continue
            seen_wires.add(wire)
            samples.append(
                Sample(
                    sample_id=f"{split_name}_{family}_{created:05d}",
                    request=req,
                    label=family,
                    label_id=LABEL_TO_ID[family],
                    template_id=spec.template_id,
                    split=split_name,
                    source="synthetic",
                )
            )
            created += 1

    rng.shuffle(samples)
    return samples


def generate_benchmark_corpus(
    train_size: int = 3000,
    val_size: int = 1000,
    test_size: int = 2000,
    seed: int = 42,
    benign_ratio_train: float = 0.5,
    benign_ratio_val: float = 0.5,
    benign_ratio_test: float = 0.6,
) -> dict[str, list[Sample]]:
    """Generate stratified train/val/test splits with zero template leakage."""
    rng = random.Random(seed)
    all_templates = _build_templates()

    by_split: dict[str, dict[str, list[TemplateSpec]]] = {
        "train": {c: [] for c in LABEL_TO_ID},
        "val": {c: [] for c in LABEL_TO_ID},
        "test": {c: [] for c in LABEL_TO_ID},
    }
    for spec in all_templates:
        by_split[spec.split_group][spec.family].append(spec)

    seen_wires: set[str] = set()
    train = _generate_split(
        "train", train_size, benign_ratio_train, by_split["train"], rng, seen_wires
    )
    val = _generate_split("val", val_size, benign_ratio_val, by_split["val"], rng, seen_wires)
    test = _generate_split("test", test_size, benign_ratio_test, by_split["test"], rng, seen_wires)

    assert_zero_template_leakage(train, val, test)
    return {"train": train, "val": val, "test": test}


def save_corpus(corpus: dict[str, list[Sample]], output_dir: str | Path) -> dict[str, int]:
    """Persist train/val/test JSONL files and return per-split sample counts."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for split, items in corpus.items():
        save_jsonl(items, out / f"{split}.jsonl")
        counts[split] = len(items)
    summary_path = out / "manifest.json"
    summary_path.write_text(json.dumps({"counts": counts}, indent=2), encoding="utf-8")
    return counts
