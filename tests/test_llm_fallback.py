"""Tests for utils/llm_fallback.py - explicit, observable, circuit-breaking
LLM provider fallback (P1 fix).

Root causes this replaces LangChain's `.with_fallbacks()` for:
  1. No way to find out which provider actually served a call - real
     production feedback showed Gemini intermittently returning 504
     Gateway Timeout, but RunMetrics.provider_used just reported whatever
     was CONFIGURED as primary regardless of what actually answered.
  2. An unhealthy provider was retried on every request as if nothing were
     wrong - wasting the full call timeout on a provider very likely to
     fail again immediately.
"""

from unittest.mock import Mock

import pytest

from utils.instrumentation import track_metrics
from utils.llm_fallback import (
    CIRCUIT_FAILURE_THRESHOLD,
    FallbackLLM,
    reset_provider_health,
    resolve_fallback_order,
)

SUPPORTED = ("groq", "gemini", "ollama")


@pytest.fixture(autouse=True)
def _reset_circuit_state():
    # Circuit-breaker state is module-level (a real provider outage affects
    # every chain, not just one test's chain) - reset it around every test
    # so failures induced by one test can't leave a circuit open for the
    # next.
    reset_provider_health()
    yield
    reset_provider_health()


# ---------------------------------------------------------------------------
# resolve_fallback_order
# ---------------------------------------------------------------------------

def test_default_order_prefers_ollama_over_gemini(monkeypatch):
    monkeypatch.delenv("LLM_FALLBACK_ORDER", raising=False)
    order = resolve_fallback_order("groq", SUPPORTED)
    assert order == ["ollama", "gemini"]


def test_default_order_excludes_the_primary_provider():
    order = resolve_fallback_order("ollama", SUPPORTED)
    assert "ollama" not in order
    # gemini comes first (it's in DEFAULT_FALLBACK_ORDER), groq is appended
    # afterward since it isn't mentioned in the default order at all.
    assert order == ["gemini", "groq"]


def test_env_var_overrides_the_default_order(monkeypatch):
    monkeypatch.setenv("LLM_FALLBACK_ORDER", "gemini,ollama")
    order = resolve_fallback_order("groq", SUPPORTED)
    assert order == ["gemini", "ollama"]


def test_never_silently_drops_a_configured_provider_missing_from_the_env_order(monkeypatch):
    # LLM_FALLBACK_ORDER only mentions one other provider - the remaining
    # supported provider must still be appended, not silently dropped.
    monkeypatch.setenv("LLM_FALLBACK_ORDER", "gemini")
    order = resolve_fallback_order("groq", SUPPORTED)
    assert set(order) == {"gemini", "ollama"}
    assert order[0] == "gemini"  # explicit order still takes priority


def test_order_never_includes_the_primary_even_if_env_lists_it(monkeypatch):
    monkeypatch.setenv("LLM_FALLBACK_ORDER", "groq,ollama,gemini")
    order = resolve_fallback_order("groq", SUPPORTED)
    assert "groq" not in order
    assert order == ["ollama", "gemini"]


def test_unknown_provider_in_env_order_is_ignored(monkeypatch):
    monkeypatch.setenv("LLM_FALLBACK_ORDER", "bedrock,ollama,gemini")
    order = resolve_fallback_order("groq", SUPPORTED)
    assert order == ["ollama", "gemini"]


# ---------------------------------------------------------------------------
# FallbackLLM - success/failure/observability
# ---------------------------------------------------------------------------

def _runnable(return_value=None, exc=None):
    m = Mock()
    if exc is not None:
        m.invoke = Mock(side_effect=exc)
    else:
        m.invoke = Mock(return_value=return_value)
    return m


def test_primary_success_never_touches_fallbacks():
    primary = _runnable(return_value="primary answer")
    fallback = _runnable(return_value="fallback answer")
    chain = FallbackLLM([("groq", primary), ("ollama", fallback)], label="test")
    assert chain.invoke("hi") == "primary answer"
    fallback.invoke.assert_not_called()


def test_falls_through_to_the_next_provider_on_failure():
    primary = _runnable(exc=RuntimeError("groq down"))
    fallback = _runnable(return_value="ollama answer")
    chain = FallbackLLM([("groq", primary), ("ollama", fallback)], label="test")
    assert chain.invoke("hi") == "ollama answer"


def test_raises_the_last_exception_when_every_provider_fails():
    primary = _runnable(exc=RuntimeError("groq down"))
    fallback = _runnable(exc=RuntimeError("ollama down too"))
    chain = FallbackLLM([("groq", primary), ("ollama", fallback)], label="test")
    with pytest.raises(RuntimeError, match="ollama down too"):
        chain.invoke("hi")


def test_records_the_provider_that_actually_served_the_call():
    primary = _runnable(exc=RuntimeError("groq down"))
    fallback = _runnable(return_value="answer")
    chain = FallbackLLM([("groq", primary), ("ollama", fallback)], label="test")
    with track_metrics("req-1") as metrics:
        chain.invoke("hi")
        assert metrics.provider_used == "ollama"  # NOT "groq", even though groq is primary/configured


def test_records_the_primary_provider_on_a_clean_success():
    primary = _runnable(return_value="answer")
    chain = FallbackLLM([("groq", primary)], label="test")
    with track_metrics("req-1") as metrics:
        chain.invoke("hi")
        assert metrics.provider_used == "groq"


# ---------------------------------------------------------------------------
# Circuit breaker
# ---------------------------------------------------------------------------

def test_circuit_opens_after_the_failure_threshold_and_skips_the_provider():
    flaky = _runnable(exc=RuntimeError("504 Gateway Timeout"))
    healthy = _runnable(return_value="ollama answer")
    chain = FallbackLLM([("gemini", flaky), ("ollama", healthy)], label="test")

    for _ in range(CIRCUIT_FAILURE_THRESHOLD):
        assert chain.invoke("hi") == "ollama answer"

    # Circuit should now be open for gemini - it must not even be attempted.
    flaky.invoke.reset_mock()
    assert chain.invoke("hi") == "ollama answer"
    flaky.invoke.assert_not_called()


def test_a_successful_call_resets_the_failure_count():
    provider = Mock()
    provider.invoke = Mock(side_effect=[RuntimeError("blip"), "ok", "ok again"])
    healthy = _runnable(return_value="fallback used")
    chain = FallbackLLM([("gemini", provider), ("ollama", healthy)], label="test")

    # First call: gemini fails once, falls through to ollama.
    assert chain.invoke("hi") == "fallback used"
    # Second call: gemini succeeds - failure count should reset, not
    # accumulate toward the threshold from the earlier failure.
    assert chain.invoke("hi") == "ok"
    assert chain.invoke("hi") == "ok again"


def test_all_providers_with_open_circuits_raises_without_ever_attempting_a_call():
    flaky_a = _runnable(exc=RuntimeError("down"))
    flaky_b = _runnable(exc=RuntimeError("also down"))
    chain = FallbackLLM([("gemini", flaky_a), ("ollama", flaky_b)], label="test")

    for _ in range(CIRCUIT_FAILURE_THRESHOLD):
        with pytest.raises(RuntimeError):
            chain.invoke("hi")

    flaky_a.invoke.reset_mock()
    flaky_b.invoke.reset_mock()
    with pytest.raises(RuntimeError, match="open circuit"):
        chain.invoke("hi")
    flaky_a.invoke.assert_not_called()
    flaky_b.invoke.assert_not_called()


def test_empty_provider_list_is_rejected_at_construction():
    with pytest.raises(ValueError):
        FallbackLLM([], label="test")
