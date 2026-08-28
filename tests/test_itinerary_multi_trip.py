"""AUTHENTICATION, USER OWNERSHIP & SECURE TRIP ACCESS milestone - section 7
(MULTIPLE TRIPS) and the itinerary-retrieval-specific required tests
(17-20): "show my itinerary" resolves against the AUTHENTICATED user's
CURRENT session with zero LLM calls, and a destination-scoped request
("show my Goa itinerary") disambiguates across that user's trips rather
than silently guessing when more than one matches.
"""

from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

import main
from repositories.trip_plan_repository import InMemoryTripPlanRepository
from schemas.trip import TripRequestExtraction
from services.trip_plan_service import TripPlanService
from tests.conftest import register_and_login


@pytest.fixture(autouse=True)
def isolated_trip_plan_service(monkeypatch):
    service = TripPlanService(InMemoryTripPlanRepository())
    monkeypatch.setattr(main, "trip_plan_service", service)
    return service


@pytest.fixture(autouse=True)
def bypass_rate_limiting(monkeypatch):
    monkeypatch.setattr(main, "_is_rate_limited", lambda client_id: (False, 0.0))


def _geocoder():
    def _search(query, limit=3):
        return [{
            "formatted": query, "country": "Testland", "lat": 15.0, "lon": 74.0,
            "rank": {"confidence": 0.95}, "place_id": f"pid-{query}",
        }]
    return Mock(search=Mock(side_effect=_search))


def _patch_tool_services(monkeypatch):
    monkeypatch.setattr(main.graph_builder.weather_tools, "weather_service", Mock(
        get_forecast_weather=Mock(return_value={"list": []}),
    ))
    monkeypatch.setattr(main.graph_builder.place_search_tools, "geoapify_search", Mock(
        search_attractions=Mock(return_value=[{"name": f"Attraction {i}", "lat": 15.0 + i, "lon": 73.0 + i} for i in range(4)]),
        search_restaurants=Mock(return_value=[{"name": f"Restaurant {i}", "lat": None, "lon": None} for i in range(4)]),
        search_activities=Mock(return_value=[{"name": f"Activity {i}", "lat": None, "lon": None} for i in range(4)]),
        search_transportation=Mock(return_value=[]),
    ))
    monkeypatch.setattr(main.graph_builder.place_search_tools, "tavily_search", Mock(
        tavily_search_transportation=Mock(return_value="Local taxis available"),
    ))
    monkeypatch.setattr(main.graph_builder.currency_converter_tools, "currency_service", Mock())
    monkeypatch.setattr(main.graph_builder.place_search_tools, "geocoder", _geocoder())


def _plan_a_trip(monkeypatch, client, session_id, destination="Goa", days=4):
    monkeypatch.setattr(
        main.graph_builder, "extraction_llm",
        Mock(invoke=Mock(return_value=TripRequestExtraction(destination=destination, duration_days=days))),
    )
    monkeypatch.setattr(
        main.graph_builder, "synthesis_llm",
        Mock(invoke=Mock(return_value=Mock(content=f"# {days}-Day {destination} Trip\n\nEnjoy your trip!"))),
    )
    _patch_tool_services(monkeypatch)
    resp = client.post("/query", json={"question": f"Plan a trip to {destination} for {days} days", "session_id": session_id})
    assert resp.status_code == 200, resp.text
    return resp


def _explosive_extraction_llm():
    return Mock(invoke=Mock(side_effect=AssertionError(
        "extraction_llm.invoke should NOT be called for itinerary retrieval"
    )))


def _explosive_react():
    return Mock(side_effect=AssertionError("react_app.invoke should NOT be called for itinerary retrieval"))


def _capture_metrics(monkeypatch):
    captured = {}
    original_info = main.logger.info

    def capturing_info(msg, *args, **kwargs):
        if isinstance(msg, str) and msg == "request_id=%s metrics=%s" and len(args) == 2:
            captured["fields"] = args[1]
        return original_info(msg, *args, **kwargs)

    monkeypatch.setattr(main.logger, "info", capturing_info)
    return captured


# ---------------------------------------------------------------------------
# 17/18. "show my itinerary" uses the authenticated user's CURRENT session,
# zero LLM calls
# ---------------------------------------------------------------------------

def test_show_my_itinerary_uses_current_session_with_zero_llm_calls(monkeypatch):
    client, _ = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client, "session-current", destination="Goa", days=3)

    monkeypatch.setattr(main.graph_builder, "extraction_llm", _explosive_extraction_llm())
    monkeypatch.setattr(main.react_app, "invoke", _explosive_react())
    metrics = _capture_metrics(monkeypatch)

    resp = client.post("/query", json={"question": "show my itinerary", "session_id": "session-current"})
    assert resp.status_code == 200
    assert "Goa" in resp.json()["answer"]
    assert metrics["fields"]["path"] == "itinerary_retrieval"
    assert metrics["fields"]["llm_calls"] == 0
    assert metrics["fields"]["tool_calls"] == 0


# ---------------------------------------------------------------------------
# 19. multiple Goa trips produce clarification instead of arbitrary
# selection
# ---------------------------------------------------------------------------

def test_multiple_goa_trips_produce_a_clarification_not_an_arbitrary_pick(monkeypatch):
    client, _ = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client, "session-goa-1", destination="Goa", days=4)
    _plan_a_trip(monkeypatch, client, "session-goa-2", destination="Goa", days=7)

    # Ask from a THIRD, unrelated session, so neither Goa trip is "the
    # current session's trip" - this forces the cross-session
    # disambiguation path.
    monkeypatch.setattr(main.graph_builder, "extraction_llm", _explosive_extraction_llm())
    monkeypatch.setattr(main.react_app, "invoke", _explosive_react())
    metrics = _capture_metrics(monkeypatch)

    resp = client.post("/query", json={"question": "show my Goa itinerary", "session_id": "session-unrelated"})
    assert resp.status_code == 200
    answer = resp.json()["answer"]
    assert "found 2" in answer.lower()
    assert "4 days" in answer or "4" in answer
    assert "7 days" in answer or "7" in answer
    assert "which one" in answer.lower()
    assert metrics["fields"]["llm_calls"] == 0


def test_a_destination_with_no_matching_trip_gives_a_clear_message_not_a_guess(monkeypatch):
    client, _ = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client, "session-goa-only", destination="Goa", days=4)

    monkeypatch.setattr(main.graph_builder, "extraction_llm", _explosive_extraction_llm())
    resp = client.post("/query", json={"question": "show my Manali itinerary", "session_id": "session-unrelated"})
    assert resp.status_code == 200
    assert "couldn't find" in resp.json()["answer"].lower()
    assert "manali" in resp.json()["answer"].lower()


# ---------------------------------------------------------------------------
# 20. current session takes precedence when unambiguous
# ---------------------------------------------------------------------------

def test_current_session_takes_precedence_even_with_another_goa_trip_elsewhere(monkeypatch):
    client, _ = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client, "session-goa-a", destination="Goa", days=4)
    _plan_a_trip(monkeypatch, client, "session-goa-b", destination="Goa", days=7)

    monkeypatch.setattr(main.graph_builder, "extraction_llm", _explosive_extraction_llm())
    metrics = _capture_metrics(monkeypatch)

    # Asked FROM session-goa-a, which already IS a Goa trip - must return
    # THAT one directly, never a clarification prompt, even though a
    # second Goa trip exists elsewhere.
    resp = client.post("/query", json={"question": "show my Goa itinerary", "session_id": "session-goa-a"})
    assert resp.status_code == 200
    answer = resp.json()["answer"]
    assert "which one" not in answer.lower()
    assert "found 2" not in answer.lower()
    assert "4-Day" in answer or "Day 1" in answer  # the actual rendered itinerary, not a prompt
    assert metrics["fields"]["llm_calls"] == 0
