# Threat Model

WAFBench evaluates HTTP request inspection models against three high-level adversarial categories. All built-in synthetic fixtures represent these categories using strictly inert, defanged placeholders.

## Scope & Categories

| Category | Description | WAFBench Families |
| :--- | :--- | :--- |
| **Input Injection** | Untrusted data crossing syntactic boundaries into interpreters or DOM parsers. | `sqli`, `xss`, `cmdi` |
| **Server-Side Resource Access** | Manipulating target URLs, headers, or filesystem parameters to reach unintended internal resources. | `ssrf`, `path_traversal` |
| **Parser & Encoding Evasion** | Layering transformations so edge parsers and downstream backends disagree on canonical tokens. | Multi-layer `L1`–`L3` mutation schedules |

## Trust Boundaries & Assumptions

- **Inspection Point:** WAFBench models sit at the HTTP reverse-proxy / API-gateway boundary and observe raw HTTP/1.1 request lines, headers, cookies, query strings, and request bodies within a bounded `max_length` window.
- **Adversary Capability:** An adversary can control request parameters, headers, and body encoding, and may apply composable evasion transforms (percent-encoding, Unicode fullwidth shifts, HTML entities, comment splitting, whitespace substitution, null-byte tokens, case randomization).
- **Defender Constraints:** Detectors must satisfy strict low-FPR targets (`0.1%` and `1.0%` FPR) and inline latency budgets (typically `<= 5 ms` p95 per request) without crashing on malformed encodings or truncated frames.

## Out of Scope

- TLS termination, volumetric DDoS mitigation, and stateful multi-request session correlation.
- Post-compromise host defense, binary analysis, or runtime application self-protection (RASP).
- Evaluating weaponized payloads against live services.
