"""Zero-build-dependency dark-mode WAF Playground, Red-Teamer & Live Telemetry UI."""

from __future__ import annotations

_PLAYGROUND_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>WAFBench Interactive Playground</title>
  <style>
    :root {
      --bg: #0b0f17;
      --panel: #121826;
      --panel-alt: #182032;
      --border: #25304a;
      --text: #e6ecf5;
      --muted: #93a1b8;
      --accent: #38bdf8;
      --allow: #10b981;
      --allow-bg: rgba(16, 185, 129, 0.14);
      --block: #f43f5e;
      --block-bg: rgba(244, 63, 94, 0.16);
      --warn: #f59e0b;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: var(--sans);
      background: radial-gradient(circle at top right, #14223a 0%, var(--bg) 42%);
      color: var(--text);
      min-height: 100vh;
    }
    header {
      padding: 18px 28px;
      border-bottom: 1px solid var(--border);
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
      background: rgba(11, 15, 23, 0.88);
    }
    .badge {
      font-family: var(--mono);
      font-size: 11px;
      padding: 3px 8px;
      border-radius: 999px;
      border: 1px solid rgba(56, 189, 248, 0.45);
      color: var(--accent);
      background: rgba(56, 189, 248, 0.1);
    }
    h1 { margin: 0; font-size: 20px; font-weight: 700; letter-spacing: -0.02em; }
    .subtitle { margin: 2px 0 0; color: var(--muted); font-size: 13px; }
    .header-links { display: flex; gap: 10px; }
    .header-links a {
      color: var(--muted);
      text-decoration: none;
      font-size: 12px;
      font-family: var(--mono);
      padding: 6px 10px;
      border: 1px solid var(--border);
      border-radius: 6px;
    }
    .header-links a:hover { color: var(--text); border-color: var(--accent); }
    main { max-width: 1280px; margin: 0 auto; padding: 20px 24px 36px; display: grid; gap: 18px; }
    .tabs { display: flex; gap: 8px; border-bottom: 1px solid var(--border); padding-bottom: 10px; }
    .tab-btn {
      padding: 8px 14px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--panel);
      color: var(--muted);
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
    }
    .tab-btn.active { color: var(--text); border-color: var(--accent); background: rgba(56, 189, 248, 0.12); }
    .tab-panel { display: none; gap: 18px; }
    .tab-panel.active { display: grid; }
    .panel { background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 18px; }
    .section-title {
      font-size: 12px;
      font-family: var(--mono);
      text-transform: uppercase;
      letter-spacing: 0.08em;
      color: var(--muted);
      margin: 0 0 12px;
    }
    .presets { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
    button {
      font-family: var(--sans);
      cursor: pointer;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--panel-alt);
      color: var(--text);
      padding: 8px 12px;
      font-size: 13px;
    }
    button:hover { border-color: var(--accent); }
    .btn-primary { background: linear-gradient(135deg, #0284c7, #2563eb); border-color: #38bdf8; font-weight: 600; }
    .btn-mutate { background: rgba(245, 158, 11, 0.14); border-color: rgba(245, 158, 11, 0.5); color: #fbbf24; font-weight: 600; }
    .btn-red { background: rgba(244, 63, 94, 0.16); border-color: rgba(244, 63, 94, 0.55); color: #fda4af; font-weight: 600; }
    textarea {
      width: 100%;
      min-height: 118px;
      background: #070a10;
      color: #dbeafe;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
      font-family: var(--mono);
      font-size: 13px;
      line-height: 1.5;
      resize: vertical;
    }
    .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; margin-top: 12px; }
    select, input[type="number"] {
      background: #070a10;
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 7px 10px;
      font-family: var(--mono);
      font-size: 12px;
    }
    label.toggle { display: inline-flex; align-items: center; gap: 6px; font-size: 13px; color: var(--muted); cursor: pointer; }
    .diff-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 12px; }
    .code-box {
      background: #070a10;
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      font-family: var(--mono);
      font-size: 12px;
      line-height: 1.5;
      word-break: break-all;
      white-space: pre-wrap;
      min-height: 52px;
    }
    .code-label { font-size: 11px; color: var(--muted); margin-bottom: 6px; font-family: var(--mono); }
    .chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
    .chip { font-family: var(--mono); font-size: 11px; padding: 2px 8px; border-radius: 999px; background: rgba(245, 158, 11, 0.14); color: #fcd34d; border: 1px solid rgba(245, 158, 11, 0.35); }
    .cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 14px; }
    .model-card { background: var(--panel-alt); border: 1px solid var(--border); border-radius: 10px; padding: 14px; display: grid; gap: 10px; }
    .model-card.block { border-color: rgba(244, 63, 94, 0.55); }
    .model-card.allow { border-color: rgba(16, 185, 129, 0.45); }
    .card-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
    .model-name { font-family: var(--mono); font-size: 14px; font-weight: 700; }
    .verdict { font-family: var(--mono); font-size: 11px; font-weight: 700; padding: 3px 9px; border-radius: 999px; text-transform: uppercase; }
    .verdict.allow { background: var(--allow-bg); color: var(--allow); }
    .verdict.block { background: var(--block-bg); color: var(--block); }
    .meta-row { display: flex; justify-content: space-between; font-size: 12px; color: var(--muted); font-family: var(--mono); }
    .bar-track { height: 7px; border-radius: 999px; background: #0a0e16; overflow: hidden; }
    .bar-fill { height: 100%; border-radius: 999px; }
    .hl-list { display: flex; flex-wrap: wrap; gap: 6px; }
    .hl-token { font-family: var(--mono); font-size: 11px; background: rgba(244, 63, 94, 0.16); color: #fda4af; border: 1px solid rgba(244, 63, 94, 0.35); border-radius: 5px; padding: 2px 6px; overflow-wrap: anywhere; }
    .kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; }
    .kpi { background: var(--panel-alt); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
    .kpi-val { font-family: var(--mono); font-size: 24px; font-weight: 700; margin-top: 4px; }
    table { width: 100%; border-collapse: collapse; font-family: var(--mono); font-size: 12px; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; }
    .status-line { font-family: var(--mono); font-size: 12px; color: var(--muted); }
  </style>
</head>
<body>
  <header>
    <div>
      <div style="display:flex;align-items:center;gap:10px;">
        <h1>WAFBench Interactive Playground</h1>
        <span class="badge">v3.0</span>
      </div>
      <p class="subtitle">Side-by-side WAF comparison, occlusion saliency, black-box adaptive red-teamer &amp; live proxy telemetry</p>
    </div>
    <div class="header-links">
      <a href="/docs" target="_blank" rel="noopener">OpenAPI /docs</a>
      <a href="__API_PREFIX__/health" target="_blank" rel="noopener">/health</a>
      <a href="__API_PREFIX__/metrics" target="_blank" rel="noopener">/metrics</a>
    </div>
  </header>

  <main>
    <div class="tabs">
      <button class="tab-btn active" type="button" data-tab="playground">Playground</button>
      <button class="tab-btn" type="button" data-tab="redteam">Adaptive Red-Teamer</button>
      <button class="tab-btn" type="button" data-tab="telemetry">Live Telemetry</button>
    </div>

    <div class="tab-panel active" id="tab-playground">
      <section class="panel">
        <h2 class="section-title">Request / Payload Inspector (Inert Demo Presets)</h2>
        <div class="presets" id="presets"></div>
        <textarea id="rawInput" spellcheck="false"></textarea>
        <div class="controls">
          <label class="toggle">Obfuscation
            <select id="obfLevel">
              <option value="0">L0 (Clean)</option>
              <option value="1">L1 (Mild)</option>
              <option value="2">L2 (Moderate)</option>
              <option value="3" selected>L3 (Heavy)</option>
            </select>
          </label>
          <label class="toggle">Family
            <select id="obfFamily">
              <option value="sqli">sqli</option>
              <option value="xss">xss</option>
              <option value="ssrf">ssrf</option>
              <option value="path_traversal">path_traversal</option>
              <option value="cmdi">cmdi</option>
              <option value="default">default</option>
            </select>
          </label>
          <label class="toggle">Explain
            <select id="explainMethod">
              <option value="auto" selected>Auto (Occlusion for Neural)</option>
              <option value="occlusion">Sliding Occlusion</option>
              <option value="native">Native</option>
            </select>
          </label>
          <label class="toggle"><input type="checkbox" id="deepCanon" /> Deep Canonicalize</label>
          <button class="btn-mutate" id="mutateBtn" type="button">Mutate Live</button>
          <button class="btn-primary" id="scoreBtn" type="button">Compare All Models</button>
          <span class="status-line" id="statusLine"></span>
        </div>
      </section>

      <section class="panel">
        <h2 class="section-title">Canonicalization Diff &amp; Parser Telemetry</h2>
        <div class="diff-grid">
          <div>
            <div class="code-label">Edge Canonical (deep=false)</div>
            <div class="code-box" id="edgeCanonBox">—</div>
          </div>
          <div>
            <div class="code-label">Deep Canonical (deep=true)</div>
            <div class="code-box" id="deepCanonBox">—</div>
          </div>
        </div>
        <div class="chips" id="anomalyChips"></div>
      </section>

      <section class="panel">
        <h2 class="section-title">Side-by-Side Model Verdicts</h2>
        <div class="cards" id="resultsGrid"></div>
      </section>
    </div>

    <div class="tab-panel" id="tab-redteam">
      <section class="panel">
        <h2 class="section-title">Black-Box Query-Budgeted Adaptive Evader (In-Process, Inert Payloads)</h2>
        <div class="controls" style="margin-top:0;margin-bottom:12px;">
          <label class="toggle">Target Model
            <select id="rtTarget"></select>
          </label>
          <label class="toggle">Query Budget
            <input type="number" id="rtBudget" value="40" min="5" max="100" style="width:76px;" />
          </label>
          <label class="toggle">Max Depth
            <input type="number" id="rtDepth" value="4" min="1" max="6" style="width:64px;" />
          </label>
          <label class="toggle"><input type="checkbox" id="rtDeep" /> Against Deep Canonicalizer</label>
          <button class="btn-red" id="runRedteamBtn" type="button">Run Adaptive Evader</button>
          <span class="status-line" id="rtStatus"></span>
        </div>
        <div class="diff-grid">
          <div>
            <div class="code-label">Search Result Summary</div>
            <div class="code-box" id="rtSummaryBox">Click "Run Adaptive Evader" to run beam search on the current Playground request.</div>
          </div>
          <div>
            <div class="code-label">Best Evading / Mutated HTTP Request</div>
            <div class="code-box" id="rtPayloadBox">—</div>
          </div>
        </div>
      </section>
    </div>

    <div class="tab-panel" id="tab-telemetry">
      <section class="panel">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
          <h2 class="section-title" style="margin:0;">Live WAF Telemetry &amp; Audit Events</h2>
          <button type="button" id="refreshTelBtn">Refresh</button>
        </div>
        <div class="kpi-grid" id="kpiGrid">
          <div class="kpi"><div class="code-label">Total Inspected</div><div class="kpi-val" id="kpiTotal">0</div></div>
          <div class="kpi"><div class="code-label">Allowed</div><div class="kpi-val" style="color:var(--allow)" id="kpiAllow">0</div></div>
          <div class="kpi"><div class="code-label">Blocked</div><div class="kpi-val" style="color:var(--block)" id="kpiBlock">0</div></div>
          <div class="kpi"><div class="code-label">Escalation Rate</div><div class="kpi-val" style="color:var(--warn)" id="kpiEsc">0.0%</div></div>
          <div class="kpi"><div class="code-label">Rolling RPS (60s)</div><div class="kpi-val" style="color:var(--accent)" id="kpiRps">0.00</div></div>
        </div>
        <div style="overflow-x:auto;margin-top:16px;">
          <table>
            <thead>
              <tr><th>Req ID</th><th>Method</th><th>Path</th><th>Mode</th><th>Verdict</th><th>Family</th><th>Risk</th><th>Esc</th><th>Latency</th></tr>
            </thead>
            <tbody id="auditBody"></tbody>
          </table>
        </div>
      </section>
    </div>
  </main>

  <script>
    const API = "__API_PREFIX__";
    const PRESETS = [
      { label: "Benign API Call", family: "default", raw: "GET /api/v1/items?q=how+to+select+the+best+union+plan&page=2 HTTP/1.1\r\nHost: app.example.invalid\r\nAccept: application/json\r\n\r\n" },
      { label: "Obfuscated SQLi", family: "sqli", raw: "GET /api/v1/search?q=alpha' UN/**/ION SE/**/LECT bench_col FROM bench_tbl --  HTTP/1.1\r\nHost: app.example.invalid\r\nAccept: application/json\r\n\r\n" },
      { label: "Polyglot XSS", family: "xss", raw: "GET /comments/preview?text=\"><svg/onload=bench_mark(1)><script>noop(1)<\/script> HTTP/1.1\r\nHost: app.example.invalid\r\nAccept: text/html\r\n\r\n" },
      { label: "SSRF Internal Probe", family: "ssrf", raw: "GET /api/v1/fetch?url=http://192.0.2.10:8080/internal/status HTTP/1.1\r\nHost: app.example.invalid\r\nAccept: application/json\r\n\r\n" },
      { label: "Path Traversal", family: "path_traversal", raw: "GET /files/download?file=..%2f..%2f..%2fsandbox_fixture%2fitem.txt HTTP/1.1\r\nHost: app.example.invalid\r\nAccept: application/octet-stream\r\n\r\n" }
    ];

    const rawInput = document.getElementById("rawInput");
    const obfLevel = document.getElementById("obfLevel");
    const obfFamily = document.getElementById("obfFamily");
    const explainMethod = document.getElementById("explainMethod");
    const deepCanon = document.getElementById("deepCanon");
    const statusLine = document.getElementById("statusLine");
    const edgeCanonBox = document.getElementById("edgeCanonBox");
    const deepCanonBox = document.getElementById("deepCanonBox");
    const anomalyChips = document.getElementById("anomalyChips");
    const resultsGrid = document.getElementById("resultsGrid");
    const presetsEl = document.getElementById("presets");
    const rtTarget = document.getElementById("rtTarget");
    let mutateSeed = 42;

    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
        if (btn.dataset.tab === "telemetry") refreshTelemetry();
      });
    });

    function clearEl(el) { while (el.firstChild) el.removeChild(el.firstChild); }

    PRESETS.forEach((p) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.textContent = p.label;
      btn.addEventListener("click", () => { rawInput.value = p.raw; obfFamily.value = p.family; compareAll(); });
      presetsEl.appendChild(btn);
    });
    rawInput.value = PRESETS[1].raw;
    obfFamily.value = PRESETS[1].family;

    async function loadModels() {
      try {
        const resp = await fetch(API + "/models");
        if (!resp.ok) return;
        const models = await resp.json();
        clearEl(rtTarget);
        models.forEach((m) => {
          const opt = document.createElement("option");
          opt.value = m.name;
          opt.textContent = m.name + " (" + m.model_type + ")";
          rtTarget.appendChild(opt);
        });
      } catch (_err) {}
    }

    function renderCard(item) {
      const card = document.createElement("div");
      card.className = "model-card " + (item.verdict === "block" ? "block" : "allow");
      const head = document.createElement("div");
      head.className = "card-head";
      const name = document.createElement("span");
      name.className = "model-name";
      name.textContent = item.model_name;
      const badge = document.createElement("span");
      badge.className = "verdict " + item.verdict;
      badge.textContent = item.verdict.toUpperCase() + " · " + item.attack_family;
      head.appendChild(name); head.appendChild(badge); card.appendChild(head);

      const meta = document.createElement("div");
      meta.className = "meta-row";
      const rSpan = document.createElement("span");
      rSpan.textContent = "risk=" + (item.risk_score * 100).toFixed(1) + "% (thr=" + (item.threshold * 100).toFixed(1) + "%)";
      const lSpan = document.createElement("span");
      lSpan.textContent = item.latency_ms.toFixed(2) + " ms";
      meta.appendChild(rSpan); meta.appendChild(lSpan); card.appendChild(meta);

      const track = document.createElement("div");
      track.className = "bar-track";
      const fill = document.createElement("div");
      fill.className = "bar-fill";
      fill.style.width = Math.max(2, Math.min(100, item.risk_score * 100)) + "%";
      fill.style.background = item.verdict === "block" ? "#f43f5e" : "#10b981";
      track.appendChild(fill); card.appendChild(track);

      if (item.highlights && item.highlights.length > 0) {
        const hlWrap = document.createElement("div");
        hlWrap.className = "hl-list";
        item.highlights.forEach((h) => {
          const tok = document.createElement("span");
          tok.className = "hl-token";
          tok.title = h.reason + " (w=" + h.weight + ")";
          tok.textContent = h.text;
          hlWrap.appendChild(tok);
        });
        card.appendChild(hlWrap);
      }
      return card;
    }

    async function mutateLive() {
      statusLine.textContent = "Mutating...";
      mutateSeed += 7;
      try {
        const resp = await fetch(API + "/mutate", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ raw_http: rawInput.value, level: parseInt(obfLevel.value, 10), family: obfFamily.value, seed: mutateSeed })
        });
        if (!resp.ok) throw new Error("HTTP " + resp.status);
        const data = await resp.json();
        rawInput.value = data.mutated_raw_http;
        statusLine.textContent = "Applied: " + (data.transforms.join(", ") || "none");
        await compareAll();
      } catch (err) { statusLine.textContent = "Mutate failed: " + err.message; }
    }

    async function compareAll() {
      statusLine.textContent = "Scoring...";
      try {
        const resp = await fetch(API + "/compare", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ raw_http: rawInput.value, deep_canonicalize: deepCanon.checked, explain: true, explain_method: explainMethod.value, top_k: 5 })
        });
        if (!resp.ok) throw new Error("HTTP " + resp.status);
        const data = await resp.json();
        edgeCanonBox.textContent = data.edge_canonical || "—";
        deepCanonBox.textContent = data.deep_canonical || "—";
        clearEl(anomalyChips);
        (data.anomalies || []).forEach((flag) => {
          const chip = document.createElement("span");
          chip.className = "chip"; chip.textContent = flag; anomalyChips.appendChild(chip);
        });
        clearEl(resultsGrid);
        data.results.forEach((item) => resultsGrid.appendChild(renderCard(item)));
        statusLine.textContent = "Scored " + data.results.length + " model(s) in " + data.total_latency_ms.toFixed(2) + " ms";
      } catch (err) { statusLine.textContent = "Score failed: " + err.message; }
    }

    async function runRedteam() {
      const rtStatus = document.getElementById("rtStatus");
      rtStatus.textContent = "Searching...";
      try {
        const resp = await fetch(API + "/redteam", {
          method: "POST", headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            raw_http: rawInput.value,
            target_model: rtTarget.value,
            family: obfFamily.value,
            max_queries: parseInt(document.getElementById("rtBudget").value, 10) || 40,
            max_depth: parseInt(document.getElementById("rtDepth").value, 10) || 4,
            deep_canonicalize: document.getElementById("rtDeep").checked
          })
        });
        if (!resp.ok) throw new Error("HTTP " + resp.status);
        const r = await resp.json();
        document.getElementById("rtSummaryBox").textContent =
          "Outcome: " + (r.evaded ? "EVADED" : "DEFENDED") +
          "\nInitial Risk: " + (r.initial_risk * 100).toFixed(2) + "%" +
          "\nFinal Risk:   " + (r.final_risk * 100).toFixed(2) + "% (thr=" + (r.threshold * 100).toFixed(2) + "%)" +
          "\nQueries Used: " + r.queries_used + " | Depth: " + r.depth +
          "\nChain: " + (r.transform_chain.join(" -> ") || "(none)");
        document.getElementById("rtPayloadBox").textContent = r.evaded_raw_http;
        rtStatus.textContent = r.evaded ? "Evaded in " + r.queries_used + " queries" : "Held after " + r.queries_used + " queries";
      } catch (err) { rtStatus.textContent = "Error: " + err.message; }
    }

    async function refreshTelemetry() {
      try {
        const resp = await fetch(API + "/telemetry");
        if (!resp.ok) return;
        const t = await resp.json();
        document.getElementById("kpiTotal").textContent = String(t.total || 0);
        document.getElementById("kpiAllow").textContent = String(t.allowed || 0);
        document.getElementById("kpiBlock").textContent = String(t.blocked || 0);
        document.getElementById("kpiEsc").textContent = ((t.escalation_rate || 0) * 100).toFixed(1) + "%";
        document.getElementById("kpiRps").textContent = (t.rps_60s || 0).toFixed(2);
        const tbody = document.getElementById("auditBody");
        clearEl(tbody);
        (t.recent || []).slice(0, 30).forEach((row) => {
          const tr = document.createElement("tr");
          [row.request_id, row.method, row.path, row.mode, row.verdict.toUpperCase(), row.attack_family, (row.risk_score * 100).toFixed(1) + "%", row.escalated ? "yes" : "no", row.latency_ms.toFixed(2) + "ms"].forEach((val) => {
            const td = document.createElement("td");
            td.textContent = String(val);
            tr.appendChild(td);
          });
          tbody.appendChild(tr);
        });
      } catch (_err) {}
    }

    document.getElementById("mutateBtn").addEventListener("click", mutateLive);
    document.getElementById("scoreBtn").addEventListener("click", compareAll);
    document.getElementById("runRedteamBtn").addEventListener("click", runRedteam);
    document.getElementById("refreshTelBtn").addEventListener("click", refreshTelemetry);
    deepCanon.addEventListener("change", compareAll);
    explainMethod.addEventListener("change", compareAll);
    loadModels().then(compareAll);
  </script>
</body>
</html>
"""


def render_playground_html(api_prefix: str = "/v1") -> str:
    """Return the self-contained dark-mode interactive WAF playground HTML."""
    return _PLAYGROUND_TEMPLATE.replace("__API_PREFIX__", api_prefix.rstrip("/"))
