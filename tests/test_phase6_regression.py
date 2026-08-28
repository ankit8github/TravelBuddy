"""AUTHENTICATION, USER OWNERSHIP & SECURE TRIP ACCESS milestone -
REGRESSION (required tests 35-40): the pre-existing behaviors this
milestone was explicitly told to preserve, now exercised THROUGH an
authenticated request (every /query call in this suite already goes
through auth - see tests/conftest.py's register_and_login) rather than
against the old, unauthenticated route.

This file is deliberately a small, focused smoke-check layer, not a
duplicate of the full pre-existing coverage: direct weather, direct
currency, deterministic planning, ReAct fallback, and provider fallback
already have extensive dedicated coverage in tests/test_query_routing.py
(updated for auth as part of this milestone - see that file), and secret
redaction has its own dedicated tests/test_redaction.py (unaffected by
auth at all - it operates on strings, not requests). What's specifically
worth asserting HERE, once each, is that authentication did not somehow
change or break the answer these paths already produce.
"""

from unittest.mock import Mock

import pytest

import main
from repositories.trip_plan_repository import InMemoryTripPlanRepository
from schemas.trip import TripRequestExtraction
from services.trip_plan_service import TripPlanService
from tests.conftest import register_and_login
from utils.redaction import redact_secrets


@pytest.fixture(autouse=True)
def isolated_trip_plan_service(monkeypatch):
    service = TripPlanService(InMemoryTripPlanRepository())
    monkeypatch.setattr(main, "trip_plan_service", service)
    return service


def _default_geocoder():
    return Mock(search=Mock(return_value=[
        {"formatted": "Goa, India", "country": "India", "lat": 15.2993, "lon": 74.1240,
         "rank": {"confidence": 0.95}, "place_id": "pid"},
    ]))


def _patch_tool_services(monkeypatch):
    monkeypatch.setattr(main.graph_builder.weather_tools, "weather_service", Mock(
        get_current_weather=Mock(return_value={"main": {"temp": 26.2}, "weather": [{"description": "clear sky"}]}),
        get_forecast_weather=Mock(return_value={"list": []}),
    ))
    monkeypatch.setattr(main.graph_builder.place_search_tools, "geoapify_search", Mock(
        search_attractions=Mock(return_value=[{"name": "Fort Aguada", "lat": 15.5, "lon": 73.7}]),
        search_restaurants=Mock(return_value=[{"name": "Cafe", "lat": None, "lon": None}]),
        search_activities=Mock(return_value=[{"name": "Water Sports", "lat": None, "lon": None}]),
        search_transportation=Mock(return_value=[]),
    ))
    monkeypatch.setattr(main.graph_builder.place_search_tools, "tavily_search", Mock(
        tavily_search_transportation=Mock(return_value="Local taxis available"),
    ))
    monkeypatch.setattr(main.graph_builder.currency_converter_tools, "currency_service", Mock(convert=Mock(return_value=41500.0)))
    monkeypatch.setattr(main.graph_builder.place_search_tools, "geocoder", _default_geocoder())


# 35. existing weather direct path remains working
def test_direct_weather_still_works_for_an_authenticated_user(monkeypatch):
    client, _ = register_and_login(main.app)
    _patch_tool_services(monkeypatch)
    resp = client.post("/query", json={"question": "What's the weather in Goa?"})
    assert resp.status_code == 200
    assert "26.2" in resp.json()["answer"]


# 36. currency direct path remains working
def test_direct_currency_still_works_for_an_authenticated_user(monkeypatch):
    client, _ = register_and_login(main.app)
    _patch_tool_services(monkeypatch)
    resp = client.post("/query", json={"question": "Convert 500 USD to INR"})
    assert resp.status_code == 200
    assert "INR" in resp.json()["answer"]


# 37. deterministic trip planning remains working
def test_deterministic_trip_planning_still_works_for_an_authenticated_user(monkeypatch):
    client, _ = register_and_login(main.app)
    monkeypatch.setattr(
        main.graph_builder, "extraction_llm",
        Mock(invoke=Mock(return_value=TripRequestExtraction(destination="Goa", duration_days=3))),
    )
    monkeypatch.setattr(
        main.graph_builder, "synthesis_llm",
        Mock(invoke=Mock(return_value=Mock(content="# 3-Day Goa Trip\n\nEnjoy your trip!"))),
    )
    _patch_tool_services(monkeypatch)
    resp = client.post("/query", json={"question": "Plan a trip to Goa for 3 days"})
    assert resp.status_code == 200
    assert "Goa" in resp.json()["answer"]


# 38. ReAct fallback remains working
def test_react_fallback_still_works_for_an_authenticated_user(monkeypatch):
    client, _ = register_and_login(main.app)
    monkeypatch.setattr(
        main.graph_builder, "extraction_llm",
        Mock(invoke=Mock(return_value=TripRequestExtraction(destination=None, duration_days=None))),
    )
    fake_output = {"messages": [Mock(content="Sure, here's an answer via ReAct.")]}
    monkeypatch.setattr(main.react_app, "invoke", Mock(return_value=fake_output))
    resp = client.post("/query", json={"question": "actually, can we swap it for a different city?"})
    assert resp.status_code == 200
    assert resp.json()["answer"] == "Sure, here's an answer via ReAct."


# 39. provider fallback remains working
def test_provider_fallback_still_reported_correctly_for_an_authenticated_user(monkeypatch):
    from utils.llm_fallback import FallbackLLM

    client, _ = register_and_login(main.app)
    primary_fails = Mock(invoke=Mock(side_effect=RuntimeError("groq down")))
    fallback_succeeds = Mock(invoke=Mock(return_value=TripRequestExtraction(destination="Goa", duration_days=3)))
    monkeypatch.setattr(
        main.graph_builder, "extraction_llm",
        FallbackLLM([("groq", primary_fails), ("ollama", fallback_succeeds)], label="structured-extraction"),
    )
    monkeypatch.setattr(main.graph_builder, "synthesis_llm", Mock(invoke=Mock(return_value=Mock(content="# 3-Day Goa Trip\n\nEnjoy!"))))
    _patch_tool_services(monkeypatch)

    captured = {}
    original_info = main.logger.info

    def capturing_info(msg, *args, **kwargs):
        if isinstance(msg, str) and msg == "request_id=%s metrics=%s" and len(args) == 2:
            captured["fields"] = args[1]
        return original_info(msg, *args, **kwargs)

    monkeypatch.setattr(main.logger, "info", capturing_info)

    resp = client.post("/query", json={"question": "Plan a trip to Goa for 3 days"})
    assert resp.status_code == 200
    assert captured["fields"]["provider_used"] == "ollama"


# 40. secret redaction remains working
def test_secret_redaction_is_unaffected_by_the_auth_layer():
    # Secret redaction operates on plain strings (log lines, error
    # messages) - it has no dependency on, or interaction with,
    # authentication at all. This just locks in that nothing about wiring
    # auth into main.py accidentally weakened it (e.g. by logging a raw
    # cookie/token value anywhere that bypasses this function).
    leaked = "GET https://api.example.com/v1/search?apiKey=SUPERSECRET123 500 Internal Server Error"
    redacted = redact_secrets(leaked)
    assert "SUPERSECRET123" not in redacted


def test_auth_cookie_value_is_never_logged_in_the_request_log_line(monkeypatch, caplog):
    import logging

    client, _ = register_and_login(main.app)
    token = client.cookies.get(main.AUTH_COOKIE_NAME)
    assert token

    with caplog.at_level(logging.INFO, logger="travelbuddy"):
        resp = client.post("/query", json={"question": "hii"})
    assert resp.status_code == 200
    for record in caplog.records:
        assert token not in record.getMessage()
