"""Secret redaction for logs, tool-output strings, and error responses.

Root cause this exists to close: several of this project's outbound HTTP
calls embed the API key directly in the request URL - Geoapify and
OpenWeather as a query parameter (`apiKey=...` / `appid=...`), and
ExchangeRate-API as a URL PATH SEGMENT (`https://.../v6/{api_key}/latest`).
`requests`' own exceptions (ConnectionError, Timeout, HTTPError, ...)
include the full request URL in their string representation - so an
unguarded `str(e)` anywhere in this codebase can leak a live API key into:
  - application logs,
  - a ToolMessage's content, which is fed straight back into the next LLM
    call's prompt (a genuine exfiltration path to a third-party provider,
    not just a local logging hygiene issue),
  - a /query error response body returned directly to the caller.

`redact_secrets()` is the one function every such call site should route
its exception text through before it's logged, returned as a tool result,
or returned as an API error message.
"""

from __future__ import annotations

import os
import re

REDACTED = "***REDACTED***"

# Every env var this project loads a secret from. Redacting by EXACT VALUE
# (not just by URL shape) means this works regardless of where in a string
# the secret shows up - a query param, a URL path segment, a header dump,
# a stray print - without needing to enumerate every provider's URL format.
_SECRET_ENV_VARS = (
    "GROQ_API_KEY",
    "GEMINI_API_KEY",
    "GEOAPIFY_API_KEY",
    "OPEN_WEATHER_API_KEY",
    "TAVILY_API_KEY",
    "EXCHANGE_RATE_API_KEY",
)

# Defense in depth for a secret this process doesn't have loaded (e.g. one
# embedded in a third-party library's own error message under a different
# env var name) - a generic `name=VALUE`-shaped redaction for the query
# param names actually used by this project's providers, plus common
# generic names.
_QUERY_PARAM_KEY_RE = re.compile(
    r"(?i)\b(api[_-]?key|apikey|appid|access[_-]?token|token|secret|key)=([^&\s'\"]+)"
)


def _known_secret_values() -> list[str]:
    values = []
    for name in _SECRET_ENV_VARS:
        v = os.environ.get(name)
        # Skip empty/placeholder-short values - redacting a 1-2 char value
        # would risk mangling unrelated text for no real security benefit.
        if v and len(v) >= 6:
            values.append(v)
    return values


def redact_secrets(value) -> str:
    """Best-effort redaction of API keys/secrets from a string before it is
    logged, returned as a tool result, or returned as an API error message.

    Never raises - a bug in redaction must never block real logging/error
    handling; on any internal failure this degrades to a safe placeholder
    rather than risking an unredacted return.
    """
    try:
        text = value if isinstance(value, str) else str(value)
    except Exception:
        return "<unloggable>"

    try:
        for secret in _known_secret_values():
            if secret and secret in text:
                text = text.replace(secret, REDACTED)
        text = _QUERY_PARAM_KEY_RE.sub(lambda m: f"{m.group(1)}={REDACTED}", text)
        return text
    except Exception:
        return "<redaction failed>"
