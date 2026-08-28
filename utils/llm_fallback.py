"""Explicit, observable, circuit-breaking LLM provider fallback.

Replaces LangChain's built-in `.with_fallbacks()` for this project's three
LLM "shapes" (tool-calling / structured-extraction / synthesis - see
Agent/Agentic_Workflow.GraphBuilder._build_fallback_chain). Two concrete,
live-confirmed problems with the previous mechanism:

  1. `.with_fallbacks()` gives no way to find out which provider actually
     served a call - main.py used to just log/record whatever
     LLM_PROVIDER was CONFIGURED as primary, even on a request that
     silently fell through to a fallback. Real debugging needs to know
     which provider actually answered.
  2. A provider that is currently unhealthy (live-observed: Gemini
     intermittently returning 504 Gateway Timeout) was retried on every
     single request as if nothing were wrong, spending the full call
     timeout on a provider very likely to fail again immediately instead
     of moving on to a provider that's actually up.

FallbackLLM tries providers in an explicit, configurable order; records
which one succeeded (or that all failed) into the active request's
RunMetrics via utils.instrumentation.current_metrics(); and skips (without
even attempting a call) any provider whose circuit is currently open from
too many recent consecutive failures - closing it again after a cooldown so
a recovered provider is retried, not permanently exiled.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional

from utils.instrumentation import current_metrics
from utils.redaction import redact_secrets

logger = logging.getLogger("travelbuddy")

# After this many CONSECUTIVE failures, a provider's circuit opens and is
# skipped entirely (not even attempted) until the cooldown elapses.
# Configurable for tuning/tests; not meant to be tuned per-request.
CIRCUIT_FAILURE_THRESHOLD = int(os.getenv("LLM_CIRCUIT_FAILURE_THRESHOLD", "2"))
CIRCUIT_COOLDOWN_SECONDS = float(os.getenv("LLM_CIRCUIT_COOLDOWN_SECONDS", "60"))

# Preferred fallback order when LLM_FALLBACK_ORDER isn't set. Ollama (local,
# not subject to a third-party outage or rate limit) is preferred over
# Gemini, which real testing showed repeatedly returning 504 Gateway
# Timeout - it should not be treated as an equally healthy fallback by
# default. Override with the LLM_FALLBACK_ORDER env var (comma-separated
# provider names) to change this without a code change.
DEFAULT_FALLBACK_ORDER = ("ollama", "gemini")


@dataclass
class _ProviderHealth:
    consecutive_failures: int = 0
    opened_until: float = 0.0


_health_lock = threading.Lock()
_health: dict[str, _ProviderHealth] = {}


def reset_provider_health() -> None:
    """Test hook / manual-recovery hook - clear all circuit-breaker state."""
    with _health_lock:
        _health.clear()


def _is_circuit_open(provider: str) -> bool:
    with _health_lock:
        h = _health.get(provider)
        return h is not None and h.opened_until > time.monotonic()


def _record_success(provider: str) -> None:
    with _health_lock:
        _health.pop(provider, None)


def _record_failure(provider: str) -> None:
    with _health_lock:
        h = _health.setdefault(provider, _ProviderHealth())
        h.consecutive_failures += 1
        if h.consecutive_failures >= CIRCUIT_FAILURE_THRESHOLD:
            h.opened_until = time.monotonic() + CIRCUIT_COOLDOWN_SECONDS
            logger.warning(
                "Circuit opened for provider=%s after %d consecutive failures - skipping it for %.0fs",
                provider, h.consecutive_failures, CIRCUIT_COOLDOWN_SECONDS,
            )


def resolve_fallback_order(primary_provider: str, supported_providers) -> list:
    """Explicit, configurable fallback order (LLM_FALLBACK_ORDER env var,
    comma-separated provider names), defaulting to DEFAULT_FALLBACK_ORDER.
    Never silently drops a configured provider: anything in
    `supported_providers` not mentioned by the resolved order is appended
    at the end, so a new provider added to SUPPORTED_PROVIDERS stays
    reachable as a fallback even before LLM_FALLBACK_ORDER is updated for
    it.
    """
    env_value = os.getenv("LLM_FALLBACK_ORDER")
    raw_order = [p.strip().lower() for p in env_value.split(",")] if env_value else list(DEFAULT_FALLBACK_ORDER)

    order: list = []
    seen = {primary_provider}
    for p in raw_order:
        if p and p in supported_providers and p not in seen:
            order.append(p)
            seen.add(p)
    for p in supported_providers:
        if p not in seen:
            order.append(p)
            seen.add(p)
    return order


class FallbackLLM:
    """A minimal, `.invoke()`-only stand-in for a LangChain Runnable chain
    that tries `[(provider_name, runnable), ...]` in order, records which
    provider actually served the call, and skips any provider whose circuit
    is currently open. Deliberately NOT a full Runnable subclass - every
    caller in this codebase only ever calls `.invoke(...)` on these chains
    (Agent/Agentic_Workflow.py's agent_function, Agent/deterministic_planner
    .py's extract_trip_request()/synthesize_markdown()), so that's the only
    method this needs to support.
    """

    def __init__(self, providers: list, label: str):
        if not providers:
            raise ValueError("FallbackLLM needs at least one (provider_name, runnable) pair")
        self.providers = providers
        self.label = label

    def invoke(self, *args, **kwargs) -> Any:
        last_exc: Optional[Exception] = None
        attempted: list = []
        for provider_name, runnable in self.providers:
            if _is_circuit_open(provider_name):
                logger.info("Skipping provider=%s for %s chain (circuit open)", provider_name, self.label)
                continue
            attempted.append(provider_name)
            try:
                result = runnable.invoke(*args, **kwargs)
            except Exception as e:
                last_exc = e
                _record_failure(provider_name)
                # Gemini's REST API (unlike Groq/Ollama) takes its API key
                # as a `?key=...` query param - a timeout/504 exception's
                # own string form can include the full request URL, so this
                # must never be logged raw (see utils/redaction.py).
                logger.warning("Provider=%s failed for %s chain: %s", provider_name, self.label, redact_secrets(str(e)))
                continue
            _record_success(provider_name)
            m = current_metrics()
            if m is not None:
                m.provider_used = provider_name
            logger.info("Provider=%s served the %s chain call", provider_name, self.label)
            return result

        if last_exc is not None:
            logger.error(
                "All providers exhausted for %s chain (attempted=%s of %d configured): %s",
                self.label, attempted, len(self.providers), redact_secrets(str(last_exc)),
            )
            raise last_exc
        # Every provider had an open circuit - nothing was even attempted.
        raise RuntimeError(
            f"No provider available for {self.label} chain - all {len(self.providers)} configured "
            "provider(s) currently have an open circuit (recent repeated failures)"
        )
