"""Tests for utils/redaction.py - secret redaction from logs, tool-output
strings, and error responses (P1 security fix).

Root cause this closes: several of this project's HTTP calls embed the API
key directly in the request URL (Geoapify/OpenWeather as a query param,
ExchangeRate-API as a URL PATH SEGMENT) - and `requests`' own exceptions
include the full request URL in their string form. An unguarded str(e)
anywhere leaks a live key into logs, into a tool-output string fed back
into the next LLM prompt, or into a /query error response body.
"""

from utils.redaction import redact_secrets


def test_redacts_a_known_env_secret_wherever_it_appears(monkeypatch):
    monkeypatch.setenv("GEOAPIFY_API_KEY", "sk-live-abc123xyz789")
    text = "HTTPError: 500 for url: https://api.geoapify.com/v1/geocode/search?apiKey=sk-live-abc123xyz789&text=Goa"
    cleaned = redact_secrets(text)
    assert "sk-live-abc123xyz789" not in cleaned
    assert "***REDACTED***" in cleaned


def test_redacts_a_key_embedded_as_a_url_path_segment(monkeypatch):
    # ExchangeRate-API puts the key in the URL PATH, not a query string -
    # the exact-value pass (not just the query-param regex) is what catches
    # this shape.
    monkeypatch.setenv("EXCHANGE_RATE_API_KEY", "abcdef1234567890")
    text = "ConnectionError: HTTPSConnectionPool(host='v6.exchangerate-api.com', ...) /v6/abcdef1234567890/latest/USD"
    cleaned = redact_secrets(text)
    assert "abcdef1234567890" not in cleaned
    assert "***REDACTED***" in cleaned


def test_redacts_multiple_known_secrets_in_one_message(monkeypatch):
    monkeypatch.setenv("GEOAPIFY_API_KEY", "geoapify-secret-1")
    monkeypatch.setenv("OPEN_WEATHER_API_KEY", "weather-secret-2")
    text = "geoapify=geoapify-secret-1 weather=weather-secret-2"
    cleaned = redact_secrets(text)
    assert "geoapify-secret-1" not in cleaned
    assert "weather-secret-2" not in cleaned


def test_generic_query_param_redaction_catches_an_unknown_key(monkeypatch):
    # A key not loaded from any of this project's own env vars (e.g. a
    # third-party library's own error message) is still caught by the
    # generic name=VALUE pattern, as defense in depth.
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    text = "GET https://generativelanguage.googleapis.com/v1/models?key=AIzaSyNotOurs1234567890 -> 504"
    cleaned = redact_secrets(text)
    assert "AIzaSyNotOurs1234567890" not in cleaned
    assert "***REDACTED***" in cleaned


def test_leaves_ordinary_text_completely_untouched():
    text = "Currency conversion API call failed with status 500"
    assert redact_secrets(text) == text


def test_does_not_redact_short_placeholder_env_values(monkeypatch):
    # A trivially short value (e.g. a test fixture placeholder) is skipped
    # to avoid mangling unrelated text for no real security benefit.
    monkeypatch.setenv("TAVILY_API_KEY", "abc")
    text = "the word abc appears here normally"
    assert redact_secrets(text) == text


def test_handles_non_string_input_without_raising():
    assert isinstance(redact_secrets(None), str)
    assert isinstance(redact_secrets(RuntimeError("boom")), str)
    assert isinstance(redact_secrets(12345), str)


def test_exception_object_is_stringified_and_redacted(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "groq-secret-value-1")
    exc = RuntimeError("failed with key groq-secret-value-1 in it")
    cleaned = redact_secrets(exc)
    assert "groq-secret-value-1" not in cleaned
