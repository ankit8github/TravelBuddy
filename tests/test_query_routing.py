"""End-to-end routing tests for the /query endpoint's new deterministic-vs-
ReAct split (main.py._try_deterministic_pipeline).

These exercise the FastAPI route itself via TestClient, with the LLM calls
and live tool services replaced by mocks/monkeypatches - no real network,
no real LLM. The property under test is routing, not planning quality
(that's covered by tests/test_deterministic_planner.py): a fresh multi-day
trip request must go through the new pipeline WITHOUT ever calling
react_app.invoke(), and anything else (a follow-up, a simple question, or a
pipeline that fails/declines) must still go through react_app.invoke()
exactly as it did before this restructuring.
"""

from unittest.mock import Mock

from fastapi.testclient import TestClient

from tests.conftest import register_and_login

import main
from schemas.trip import TripRequestExtraction


def _default_geocoder():
    # A single, confident, unambiguous result for "Goa" - real-shaped enough
    # for resolve_trip_destination() to accept it as ResolvedDestination
    # without needing a clarification round trip in tests that aren't
    # specifically exercising that path.
    return Mock(search=Mock(return_value=[
        {"formatted": "Goa, India", "country": "India", "lat": 15.2993, "lon": 74.1240,
         "rank": {"confidence": 0.95}, "place_id": "pid"},
    ]))


def _patch_tool_services(monkeypatch, weather=None, geoapify=None, tavily=None, currency=None, geocoder=None):
    monkeypatch.setattr(main.graph_builder.weather_tools, "weather_service", weather or Mock(
        get_forecast_weather=Mock(return_value={"list": []}),
    ))
    monkeypatch.setattr(main.graph_builder.place_search_tools, "geoapify_search", geoapify or Mock(
        search_attractions=Mock(return_value=[{"name": "Fort Aguada", "lat": 15.5, "lon": 73.7}]),
        search_restaurants=Mock(return_value=[{"name": "Cafe", "lat": None, "lon": None}]),
        search_activities=Mock(return_value=[{"name": "Water Sports", "lat": None, "lon": None}]),
        search_transportation=Mock(return_value=[]),
    ))
    monkeypatch.setattr(main.graph_builder.place_search_tools, "tavily_search", tavily or Mock(
        tavily_search_transportation=Mock(return_value="Local taxis available"),
    ))
    monkeypatch.setattr(main.graph_builder.currency_converter_tools, "currency_service", currency or Mock())
    # resolve_trip_destination() is now unconditionally called for any
    # request that reaches the deterministic pipeline - without this mock
    # these tests would attempt a real network call to Geoapify's geocoding
    # endpoint with a fake API key.
    monkeypatch.setattr(main.graph_builder.place_search_tools, "geocoder", geocoder or _default_geocoder())


def test_fresh_multiday_request_uses_deterministic_pipeline_not_react(monkeypatch):
    monkeypatch.setattr(
        main.graph_builder, "extraction_llm",
        Mock(invoke=Mock(return_value=TripRequestExtraction(destination="Goa", duration_days=3))),
    )
    monkeypatch.setattr(
        main.graph_builder, "synthesis_llm",
        Mock(invoke=Mock(return_value=Mock(content="# 3-Day Goa Trip\n\nEnjoy your trip!"))),
    )
    _patch_tool_services(monkeypatch)

    react_invoke = Mock(side_effect=AssertionError("react_app.invoke should NOT be called for a fresh multi-day request"))
    monkeypatch.setattr(main.react_app, "invoke", react_invoke)

    client, _ = register_and_login(main.app)
    resp = client.post("/query", json={"question": "Plan a trip to Goa for 3 days"})

    assert resp.status_code == 200
    body = resp.json()
    assert "Goa" in body["answer"]
    react_invoke.assert_not_called()


def test_follow_up_that_is_not_a_recognized_modification_still_uses_react_agent(monkeypatch):
    # Extraction correctly finds neither destination nor duration for a
    # context-dependent follow-up (see TripRequestExtraction's docstring),
    # AND this phrasing isn't one of the specific patterns
    # utils.trip_modification.match_trip_modification() recognizes - it
    # must fall straight through to the existing ReAct agent, exactly as
    # before the PERSISTENT STRUCTURED TRIP STATE milestone. ("make day 3
    # cheaper" itself is now a RECOGNIZED modification request - see
    # test_query_routing_trip_modification.py for its new, correct
    # behavior of responding that there's no active trip rather than
    # guessing via ReAct.)
    monkeypatch.setattr(
        main.graph_builder, "extraction_llm",
        Mock(invoke=Mock(return_value=TripRequestExtraction(destination=None, duration_days=None))),
    )

    fake_output = {"messages": [Mock(content="Sure, let's swap that for a different city.")]}
    react_invoke = Mock(return_value=fake_output)
    monkeypatch.setattr(main.react_app, "invoke", react_invoke)

    client, _ = register_and_login(main.app)
    resp = client.post("/query", json={"question": "actually can we swap it for a different city instead"})

    assert resp.status_code == 200
    assert resp.json()["answer"] == "Sure, let's swap that for a different city."
    react_invoke.assert_called_once()


def test_simple_single_fact_question_still_uses_react_agent(monkeypatch):
    # destination-only extraction (no duration) - a simple question that
    # ISN'T covered by the lightweight direct-weather/direct-currency
    # router (utils/intent_router.py - see its own tests, plus
    # test_direct_weather_question_never_calls_any_llm_or_react below, for
    # bare weather questions specifically) should still stay on the
    # existing ReAct path rather than triggering a full multi-day pre-fetch
    # it doesn't need.
    monkeypatch.setattr(
        main.graph_builder, "extraction_llm",
        Mock(invoke=Mock(return_value=TripRequestExtraction(destination="Goa", duration_days=None))),
    )

    fake_output = {"messages": [Mock(content="Konkani, Marathi, and English are all widely spoken in Goa.")]}
    react_invoke = Mock(return_value=fake_output)
    monkeypatch.setattr(main.react_app, "invoke", react_invoke)

    client, _ = register_and_login(main.app)
    resp = client.post("/query", json={"question": "what language do people speak in Goa"})

    assert resp.status_code == 200
    react_invoke.assert_called_once()


def test_extraction_failure_falls_back_to_react_agent(monkeypatch):
    monkeypatch.setattr(
        main.graph_builder, "extraction_llm",
        Mock(invoke=Mock(side_effect=RuntimeError("all providers exhausted"))),
    )

    fake_output = {"messages": [Mock(content="Here's your plan.")]}
    react_invoke = Mock(return_value=fake_output)
    monkeypatch.setattr(main.react_app, "invoke", react_invoke)

    client, _ = register_and_login(main.app)
    resp = client.post("/query", json={"question": "Plan a trip to Goa for 5 days"})

    assert resp.status_code == 200
    react_invoke.assert_called_once()


def test_force_react_bypasses_deterministic_pipeline_even_for_a_qualifying_request(monkeypatch):
    # force_react is a debug/benchmark-only flag (see QueryRequest) for
    # running the exact same question through the old ReAct-only path on
    # demand, to A/B against the new deterministic path.
    extraction_llm = Mock(invoke=Mock(return_value=TripRequestExtraction(destination="Goa", duration_days=3)))
    monkeypatch.setattr(main.graph_builder, "extraction_llm", extraction_llm)

    fake_output = {"messages": [Mock(content="Here's your plan via the ReAct agent.")]}
    react_invoke = Mock(return_value=fake_output)
    monkeypatch.setattr(main.react_app, "invoke", react_invoke)

    client, _ = register_and_login(main.app)
    resp = client.post("/query", json={"question": "Plan a trip to Goa for 3 days", "force_react": True})

    assert resp.status_code == 200
    assert resp.json()["answer"] == "Here's your plan via the ReAct agent."
    react_invoke.assert_called_once()
    extraction_llm.invoke.assert_not_called()  # force_react skips the pipeline entirely, not just its output


def test_ambiguous_destination_asks_for_clarification_without_reaching_planning(monkeypatch):
    # P0 fix: an ambiguous destination must short-circuit with a
    # clarification question as the final answer - never guess, and never
    # proceed to gather_trip_data/build_deterministic_plan at all.
    monkeypatch.setattr(
        main.graph_builder, "extraction_llm",
        Mock(invoke=Mock(return_value=TripRequestExtraction(destination="Georgia", duration_days=5))),
    )
    ambiguous_geocoder = Mock(search=Mock(return_value=[
        {"formatted": "Georgia (country)", "country": "Georgia", "lat": 42.0, "lon": 43.0,
         "rank": {"confidence": 0.9}, "place_id": "a"},
        {"formatted": "Georgia, USA", "country": "United States", "lat": 33.0, "lon": -83.0,
         "rank": {"confidence": 0.88}, "place_id": "b"},
    ]))
    _patch_tool_services(monkeypatch, geocoder=ambiguous_geocoder)

    weather_calls = Mock()
    monkeypatch.setattr(main, "gather_trip_data", weather_calls)
    monkeypatch.setattr(main, "build_deterministic_plan", Mock(side_effect=AssertionError("should never be reached")))

    react_invoke = Mock(side_effect=AssertionError("react_app.invoke should NOT be called for a clarification reply"))
    monkeypatch.setattr(main.react_app, "invoke", react_invoke)

    client, _ = register_and_login(main.app)
    resp = client.post("/query", json={"question": "Plan a trip to Georgia for 5 days"})

    assert resp.status_code == 200
    body = resp.json()
    assert "Georgia" in body["answer"]
    assert "?" in body["answer"]  # a clarification question, not a plan
    weather_calls.assert_not_called()
    react_invoke.assert_not_called()


def test_unresolvable_destination_asks_for_clarification(monkeypatch):
    monkeypatch.setattr(
        main.graph_builder, "extraction_llm",
        Mock(invoke=Mock(return_value=TripRequestExtraction(destination="Xyzzyplacenotreal", duration_days=5))),
    )
    not_found_geocoder = Mock(search=Mock(return_value=[]))
    _patch_tool_services(monkeypatch, geocoder=not_found_geocoder)

    react_invoke = Mock(side_effect=AssertionError("react_app.invoke should NOT be called for a clarification reply"))
    monkeypatch.setattr(main.react_app, "invoke", react_invoke)

    client, _ = register_and_login(main.app)
    resp = client.post("/query", json={"question": "Plan a trip to Xyzzyplacenotreal for 5 days"})

    assert resp.status_code == 200
    assert "Xyzzyplacenotreal" in resp.json()["answer"]
    react_invoke.assert_not_called()


def test_deterministic_pipeline_error_falls_back_to_react_agent(monkeypatch):
    # Extraction succeeds (this DOES look like a fresh trip request), but
    # gather_trip_data/build_deterministic_plan are deliberately defensive
    # (see their own tests) - the only realistic way something downstream
    # still blows up is an unexpected bug, so we simulate exactly that
    # directly: force build_deterministic_plan to raise, and confirm
    # main.py's outer try/except in _try_deterministic_pipeline catches it
    # and the request still succeeds via the unchanged ReAct agent, not 500.
    monkeypatch.setattr(
        main.graph_builder, "extraction_llm",
        Mock(invoke=Mock(return_value=TripRequestExtraction(destination="Goa", duration_days=3))),
    )
    _patch_tool_services(monkeypatch)
    monkeypatch.setattr(main, "build_deterministic_plan", Mock(side_effect=RuntimeError("unexpected bug")))

    fake_output = {"messages": [Mock(content="Here's your plan via the fallback agent.")]}
    react_invoke = Mock(return_value=fake_output)
    monkeypatch.setattr(main.react_app, "invoke", react_invoke)

    client, _ = register_and_login(main.app)
    resp = client.post("/query", json={"question": "Plan a trip to Goa for 3 days"})
    assert resp.status_code == 200
    assert resp.json()["answer"] == "Here's your plan via the fallback agent."
    react_invoke.assert_called_once()


# ---------------------------------------------------------------------------
# Lightweight intent router (P1 fix) - direct weather/currency answers with
# ZERO LLM calls, bypassing extraction AND the ReAct agent entirely.
# ---------------------------------------------------------------------------

def test_direct_weather_question_never_calls_any_llm_or_react(monkeypatch):
    _patch_tool_services(monkeypatch)
    extraction_llm = Mock(invoke=Mock(side_effect=AssertionError("extraction_llm should NOT be called for a direct weather question")))
    monkeypatch.setattr(main.graph_builder, "extraction_llm", extraction_llm)

    weather_service = Mock(get_current_weather=Mock(return_value={
        "main": {"temp": 26.2}, "weather": [{"description": "clear sky"}],
    }))
    monkeypatch.setattr(main.graph_builder.weather_tools, "weather_service", weather_service)

    react_invoke = Mock(side_effect=AssertionError("react_app.invoke should NOT be called for a direct weather question"))
    monkeypatch.setattr(main.react_app, "invoke", react_invoke)

    client, _ = register_and_login(main.app)
    resp = client.post("/query", json={"question": "What's the weather in Goa?"})

    assert resp.status_code == 200
    body = resp.json()
    assert "26.2" in body["answer"]
    assert "clear sky" in body["answer"]
    extraction_llm.invoke.assert_not_called()
    react_invoke.assert_not_called()


def test_direct_currency_question_never_calls_any_llm_or_react(monkeypatch):
    _patch_tool_services(monkeypatch)
    extraction_llm = Mock(invoke=Mock(side_effect=AssertionError("extraction_llm should NOT be called for a direct currency question")))
    monkeypatch.setattr(main.graph_builder, "extraction_llm", extraction_llm)

    currency_service = Mock(convert=Mock(return_value=41500.0))
    monkeypatch.setattr(main.graph_builder.currency_converter_tools, "currency_service", currency_service)

    react_invoke = Mock(side_effect=AssertionError("react_app.invoke should NOT be called for a direct currency question"))
    monkeypatch.setattr(main.react_app, "invoke", react_invoke)

    client, _ = register_and_login(main.app)
    resp = client.post("/query", json={"question": "Convert 500 USD to INR"})

    assert resp.status_code == 200
    body = resp.json()
    assert "41500.00" in body["answer"] or "41500" in body["answer"]
    assert "INR" in body["answer"]
    currency_service.convert.assert_called_once_with(500.0, "USD", "INR")
    extraction_llm.invoke.assert_not_called()
    react_invoke.assert_not_called()


def test_direct_currency_failure_degrades_gracefully_not_a_500(monkeypatch):
    _patch_tool_services(monkeypatch)
    currency_service = Mock(convert=Mock(side_effect=RuntimeError("exchange rate service down")))
    monkeypatch.setattr(main.graph_builder.currency_converter_tools, "currency_service", currency_service)

    client, _ = register_and_login(main.app)
    resp = client.post("/query", json={"question": "Convert 500 USD to INR"})

    assert resp.status_code == 200
    assert "unavailable" in resp.json()["answer"].lower()


def test_direct_routes_are_bypassed_by_force_react(monkeypatch):
    # force_react is documented as forcing the ReAct agent path for A/B
    # benchmarking - the new direct-answer router must respect that flag
    # exactly like the deterministic trip pipeline already does.
    fake_output = {"messages": [Mock(content="It's sunny in Goa, via ReAct.")]}
    react_invoke = Mock(return_value=fake_output)
    monkeypatch.setattr(main.react_app, "invoke", react_invoke)

    client, _ = register_and_login(main.app)
    resp = client.post("/query", json={"question": "What's the weather in Goa?", "force_react": True})

    assert resp.status_code == 200
    assert resp.json()["answer"] == "It's sunny in Goa, via ReAct."
    react_invoke.assert_called_once()


def test_trip_planning_request_is_not_intercepted_by_the_direct_weather_router(monkeypatch):
    # A message that mentions weather but is really a trip-planning request
    # must still go through the full deterministic pipeline, not be
    # answered as a bare current-weather lookup.
    monkeypatch.setattr(
        main.graph_builder, "extraction_llm",
        Mock(invoke=Mock(return_value=TripRequestExtraction(destination="Goa", duration_days=5))),
    )
    monkeypatch.setattr(
        main.graph_builder, "synthesis_llm",
        Mock(invoke=Mock(return_value=Mock(content="# 5-Day Goa Trip\n\nEnjoy!"))),
    )
    _patch_tool_services(monkeypatch)

    react_invoke = Mock(side_effect=AssertionError("react_app.invoke should NOT be called"))
    monkeypatch.setattr(main.react_app, "invoke", react_invoke)

    client, _ = register_and_login(main.app)
    resp = client.post("/query", json={"question": "what's the weather during my 5 day trip to Goa"})

    assert resp.status_code == 200
    assert "Goa" in resp.json()["answer"]


# ---------------------------------------------------------------------------
# Provider observability (P1 fix) - provider_used must reflect whichever
# provider ACTUALLY served the call, not just whatever was configured.
# ---------------------------------------------------------------------------

def test_metrics_provider_used_reflects_the_fallback_that_actually_served_the_call(monkeypatch):
    # Root cause this fixes: provider_used used to be hardcoded to whatever
    # LLM_PROVIDER was CONFIGURED, even on a request answered by a
    # fallback - undermining the whole point of tracking it. Now it's set
    # by utils.llm_fallback.FallbackLLM as each call actually completes.
    from utils.llm_fallback import FallbackLLM

    primary_fails = Mock(invoke=Mock(side_effect=RuntimeError("groq down")))
    fallback_succeeds = Mock(invoke=Mock(return_value=TripRequestExtraction(destination="Goa", duration_days=3)))
    monkeypatch.setattr(
        main.graph_builder, "extraction_llm",
        FallbackLLM([("groq", primary_fails), ("ollama", fallback_succeeds)], label="structured-extraction"),
    )
    monkeypatch.setattr(
        main.graph_builder, "synthesis_llm",
        Mock(invoke=Mock(return_value=Mock(content="# 3-Day Goa Trip\n\nEnjoy!"))),
    )
    _patch_tool_services(monkeypatch)

    captured_metrics = {}
    original_info = main.logger.info

    def capturing_info(msg, *args, **kwargs):
        if isinstance(msg, str) and msg == "request_id=%s metrics=%s" and len(args) == 2:
            captured_metrics["fields"] = args[1]
        return original_info(msg, *args, **kwargs)

    monkeypatch.setattr(main.logger, "info", capturing_info)

    client, _ = register_and_login(main.app)
    resp = client.post("/query", json={"question": "Plan a trip to Goa for 3 days"})

    assert resp.status_code == 200
    assert "Goa" in resp.json()["answer"]
    assert captured_metrics["fields"]["provider_used"] == "ollama"  # NOT "groq", even though groq is primary
