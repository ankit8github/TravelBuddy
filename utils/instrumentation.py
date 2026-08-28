"""Lightweight, in-process request instrumentation.

No new infrastructure (no Redis/Postgres/APM agent) - this is a per-request
counter object plus one small logging hook, kept alive only for the
duration of a single /query call and logged as one structured line when it
finishes. That's deliberately proportionate: the goal is to be able to
answer "how many LLM calls, tool calls, 429s, and retries did this request
take, and how long did it take" for the V1-vs-V2 benchmark and for ongoing
debugging - not to build a metrics platform this project doesn't need yet.

Two independent pieces:

1. RunMetrics + track_metrics(): a per-request counter, stored in
   thread-local storage. FastAPI runs each sync `def` route (see main.py) in
   its own worker thread, so thread-local storage is sufficient to keep
   concurrent requests' counts from crossing into each other - no locking
   needed, and no dependency on a request-scoped context var library.

2. install_rate_limit_instrumentation(): Groq's 429-then-retry behavior
   (see the live log that motivated this whole restructuring) happens
   INSIDE the groq/httpx client libraries, not as a LangChain callback -
   there's no `on_retry` hook that fires for it. The only reliable signal
   available without patching vendored library internals is their own log
   output (httpx logs "... 429 Too Many Requests"; groq._base_client logs
   "Retrying request ... in N seconds"). A small logging.Handler attached to
   those two logger names, that only counts a line when a request's
   `track_metrics()` context is active on that thread, gets a real count
   without needing to reach into private client internals.
"""

from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class RunMetrics:
    request_id: str = ""
    path: str = "react"  # "fast_path" | "react" | "deterministic"
    provider_used: Optional[str] = None
    llm_calls: int = 0
    tool_calls: int = 0
    http_429_count: int = 0
    retry_count: int = 0
    replan_attempts: int = 0
    validation_issues: list = field(default_factory=list)
    latency_ms: float = 0.0

    def as_log_fields(self) -> dict:
        return {
            "path": self.path,
            "provider_used": self.provider_used,
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
            "http_429_count": self.http_429_count,
            "retry_count": self.retry_count,
            "replan_attempts": self.replan_attempts,
            "validation_issues": self.validation_issues,
            "latency_ms": round(self.latency_ms, 1),
        }


_thread_local = threading.local()


def current_metrics() -> Optional[RunMetrics]:
    """The RunMetrics for whatever request is currently running on this
    thread, or None if no track_metrics() context is active (e.g. this code
    is running outside a request, such as at import/startup time)."""
    return getattr(_thread_local, "metrics", None)


@contextmanager
def track_metrics(request_id: str, path: str = "react"):
    """Open a metrics-collection window for the current thread. Yields the
    RunMetrics instance so callers can increment fields directly (e.g.
    m.replan_attempts += 1) as they go, in addition to what the rate-limit
    log handler and MetricsCallbackHandler fill in automatically."""
    m = RunMetrics(request_id=request_id, path=path)
    _thread_local.metrics = m
    start = time.monotonic()
    try:
        yield m
    finally:
        m.latency_ms = (time.monotonic() - start) * 1000
        _thread_local.metrics = None


class _RateLimitLogHandler(logging.Handler):
    """Attributes 429/retry log lines from the HTTP/provider client
    libraries to whichever request is currently running on this thread.

    A logging.Handler that raises breaks logging for the entire process, so
    every path through emit() is guarded - a bug here must never take down
    real request handling.
    """

    def emit(self, record: logging.LogRecord) -> None:
        try:
            m = current_metrics()
            if m is None:
                return
            msg = record.getMessage()
            if "429" in msg or "Too Many Requests" in msg:
                m.http_429_count += 1
            if "retry" in msg.lower():
                m.retry_count += 1
        except Exception:
            pass


_installed_lock = threading.Lock()
_installed = False


def install_rate_limit_instrumentation() -> None:
    """Attach the rate-limit log handler once at process startup. Safe to
    call more than once (e.g. under pytest's module reimport / multiple
    GraphBuilder instances in one process) - only ever installs one handler
    instance per logger."""
    global _installed
    with _installed_lock:
        if _installed:
            return
        handler = _RateLimitLogHandler()
        # httpx: used by ChatGroq (OpenAI-compatible) and ChatOllama's
        # client, and logs every HTTP response line including 429s.
        # groq._base_client: the groq SDK's own logger, which is what
        # actually announces "Retrying request ... in N seconds" - httpx
        # only logs the response status, not that a retry is happening.
        for logger_name in ("httpx", "groq._base_client"):
            logging.getLogger(logger_name).addHandler(handler)
        _installed = True


try:
    from langchain_core.callbacks import BaseCallbackHandler

    class MetricsCallbackHandler(BaseCallbackHandler):
        """Counts LLM and tool invocations for whichever request is active
        on this thread. Passed into react_app.invoke(config={"callbacks":
        [...]}) for the existing ReAct path; the deterministic path (which
        calls tools as plain Python functions, not through a LangChain
        graph) increments RunMetrics fields directly instead.
        """

        def on_chat_model_start(self, serialized, messages, **kwargs) -> None:
            m = current_metrics()
            if m is not None:
                m.llm_calls += 1

        def on_llm_start(self, serialized, prompts, **kwargs) -> None:
            m = current_metrics()
            if m is not None:
                m.llm_calls += 1

        def on_tool_start(self, serialized, input_str, **kwargs) -> None:
            m = current_metrics()
            if m is not None:
                m.tool_calls += 1

except ImportError:  # pragma: no cover - langchain_core is a hard dependency of this project
    MetricsCallbackHandler = None  # type: ignore
