# Old-vs-new benchmark: "Plan a trip to Goa for 5 days"

This is the exact request that live-confirmed the Groq TPM-exhaustion bug
(5 sequential LLM round trips, 4 first-attempt 429s, ~57s latency). Use it
to compare the old ReAct-only behavior against the new deterministic
pre-fetch pipeline on your own machine, with your own Groq account - nobody
else's numbers (mine included) are a substitute for that, since 429/retry
behavior depends on your account's current rate-limit headroom at the
moment you run it.

`force_react` (added to `QueryRequest` in `main.py`) exists specifically for
this: it's a debug-only field that skips the new pipeline and forces the
original ReAct path, so you can run the identical question both ways
against the identical running server.

## 1. Start the server once

```powershell
uv run uvicorn main:app --reload
```

## 2. Run the OLD path (forces the ReAct agent, same as before this change)

```powershell
Invoke-RestMethod -Uri http://localhost:8000/query -Method Post -ContentType "application/json" `
  -Body '{"question": "Plan a trip to Goa for 5 days", "session_id": "bench-old", "force_react": true}'
```

Time it (PowerShell's `Measure-Command` wraps the same call):

```powershell
Measure-Command {
  Invoke-RestMethod -Uri http://localhost:8000/query -Method Post -ContentType "application/json" `
    -Body '{"question": "Plan a trip to Goa for 5 days", "session_id": "bench-old-2", "force_react": true}'
}
```

## 3. Run the NEW path (default - the deterministic pipeline)

```powershell
Measure-Command {
  Invoke-RestMethod -Uri http://localhost:8000/query -Method Post -ContentType "application/json" `
    -Body '{"question": "Plan a trip to Goa for 5 days", "session_id": "bench-new"}'
}
```

## 4. Pull the numbers

Each request logs one line at the end, in the same terminal running
`uvicorn`:

```
... travelbuddy request_id=<uuid> metrics={'path': ..., 'provider_used': ..., 'llm_calls': ..., 'tool_calls': ..., 'http_429_count': ..., 'retry_count': ..., 'replan_attempts': ..., 'validation_issues': [...], 'latency_ms': ...}
```

Match each `metrics=` line to its request by the `request_id` printed just
above it (also logged when the request comes in). Paste both full lines
back, plus the two `Measure-Command` outputs (`TotalSeconds`), for a real
before/after comparison - `http_429_count` and `retry_count` in particular
can only come from a live run against Groq, not from anything measured in
a sandbox without your API key.

## Known caveat

`http_429_count`/`retry_count` are counted from `httpx`/`groq._base_client`
log line text (see `utils/instrumentation.py`) - they only capture 429s and
retries from Groq specifically (OpenAI-compatible client, confirmed to log
this way from your earlier pasted terminal output). If a run falls back to
Gemini or Ollama mid-request, that provider's own errors won't be reflected
in these two specific counters, only in `llm_calls`/`latency_ms`.
