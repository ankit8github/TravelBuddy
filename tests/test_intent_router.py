"""Tests for utils/intent_router.py - deterministic, LLM-free routing for
bare weather/currency questions (P1 fix: "do not route every query through
the LLM").
"""

from utils.intent_router import match_direct_currency, match_direct_weather


# ---------------------------------------------------------------------------
# match_direct_weather
# ---------------------------------------------------------------------------

def test_matches_a_bare_current_weather_question():
    assert match_direct_weather("What's the weather in Goa?") == "Goa"


def test_matches_variations_in_phrasing():
    assert match_direct_weather("weather in Tokyo") == "Tokyo"
    assert match_direct_weather("What is the weather like in Paris") == "Paris"
    assert match_direct_weather("tell me the weather for New York") == "New York"
    assert match_direct_weather("check weather at London") == "London"


def test_is_case_insensitive():
    assert match_direct_weather("WHAT'S THE WEATHER IN goa?") == "goa"


def test_does_not_match_a_trip_planning_request_even_if_it_mentions_weather():
    # A request that also carries trip-planning intent must go through the
    # full pipeline, not be short-circuited into a bare current-weather
    # lookup for just the destination.
    assert match_direct_weather("what's the weather during my 5 day trip to Goa") is None
    assert match_direct_weather("plan a trip and check the weather in Goa") is None


def test_does_not_match_unrelated_requests():
    assert match_direct_weather("Plan a trip to Goa for 5 days") is None
    assert match_direct_weather("Make Day 3 cheaper") is None
    assert match_direct_weather("hii") is None
    assert match_direct_weather("") is None
    assert match_direct_weather("   ") is None


# ---------------------------------------------------------------------------
# match_direct_currency
# ---------------------------------------------------------------------------

def test_matches_a_bare_currency_conversion_request():
    result = match_direct_currency("Convert 500 USD to INR")
    assert result is not None
    assert result.amount == 500.0
    assert result.from_currency == "USD"
    assert result.to_currency == "INR"


def test_matches_with_decimals_and_thousands_separators():
    result = match_direct_currency("convert 1,250.50 EUR to GBP")
    assert result.amount == 1250.50
    assert result.from_currency == "EUR"
    assert result.to_currency == "GBP"


def test_matches_change_and_into_phrasing():
    result = match_direct_currency("change 100 USD into JPY")
    assert result is not None
    assert result.to_currency == "JPY"


def test_is_case_insensitive():
    result = match_direct_currency("CONVERT 500 usd TO inr")
    assert result.from_currency == "USD"
    assert result.to_currency == "INR"


def test_does_not_match_unrelated_requests():
    assert match_direct_currency("Plan a trip to Goa for 5 days") is None
    assert match_direct_currency("What's the weather in Goa?") is None
    assert match_direct_currency("hii") is None
    assert match_direct_currency("") is None


def test_does_not_match_malformed_currency_codes():
    assert match_direct_currency("convert 500 dollars to rupees") is None
