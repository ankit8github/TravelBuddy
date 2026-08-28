"""End-to-end /query tests for the PERSISTENT STRUCTURED TRIP STATE
milestone: a fresh trip request persists a TripPlan, a later message in
the SAME session can load and conversationally modify it, and every
existing behavior (routing order, response shape, no-active-trip and
version-conflict handling) degrades exactly the way the milestone's
requirements describe rather than falling back to the ReAct agent
guessing at state it doesn't have.

Uses a fresh, isolated TripPlanService(InMemoryTripPlanRepository()) per
test (monkeypatched onto main.trip_plan_service) - see
tests/test_trip_plan_repository.py / tests/test_trip_plan_service.py for
the persistence layer's own tests against both the in-memory AND the
real-SQL (SQLite-backed) repository implementations.
"""

from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

import main
from tests.conftest import internal_session_id, register_and_login, user_uuid
from repositories.trip_plan_repository import InMemoryTripPlanRepository, StaleTripPlanError
from schemas.trip import TripRequestExtraction
from services.trip_plan_service import TripPlanService


@pytest.fixture(autouse=True)
def isolated_trip_plan_service(monkeypatch):
    """Every test gets its own empty in-memory trip store - trip state
    saved by one test must never leak into another."""
    service = TripPlanService(InMemoryTripPlanRepository())
    monkeypatch.setattr(main, "trip_plan_service", service)
    return service


@pytest.fixture(autouse=True)
def bypass_rate_limiting(monkeypatch):
    """This file's tests each make 2+ /query requests (create the trip,
    then modify it) against the SAME shared, module-level, in-process rate
    limiter every other test file's requests also count against (see
    main._rate_limit_hits) - rate limiting itself already has its own
    dedicated coverage (tests/test_health.py, tests/test_instrumentation.py,
    tests/test_message_trimming.py), so this file bypasses it rather than
    risk a 429 that depends on how many OTHER test files' requests already
    landed in the current 60-second window."""
    monkeypatch.setattr(main, "_is_rate_limited", lambda client_id: (False, 0.0))


def _default_geocoder():
    return Mock(search=Mock(return_value=[
        {"formatted": "Goa, India", "country": "India", "lat": 15.2993, "lon": 74.1240,
         "rank": {"confidence": 0.95}, "place_id": "pid"},
    ]))


def _patch_tool_services(monkeypatch, geoapify=None, geocoder=None):
    monkeypatch.setattr(main.graph_builder.weather_tools, "weather_service", Mock(
        get_forecast_weather=Mock(return_value={"list": []}),
    ))
    # 4 unique places per category - enough for every day in these tests
    # (max 4-day trips) to get its OWN attraction/restaurant/activity,
    # rather than the pool running out after day 1 (see
    # Agent.deterministic_planner.build_deterministic_plan's global
    # place-uniqueness rule) - several of these tests need a REAL
    # restaurant present on a specific later day to meaningfully exercise
    # a modification against it.
    monkeypatch.setattr(main.graph_builder.place_search_tools, "geoapify_search", geoapify or Mock(
        search_attractions=Mock(return_value=[{"name": f"Attraction {i}", "lat": 15.0 + i, "lon": 73.0 + i} for i in range(4)]),
        search_restaurants=Mock(return_value=[{"name": f"Restaurant {i}", "lat": None, "lon": None} for i in range(4)]),
        search_activities=Mock(return_value=[{"name": f"Activity {i}", "lat": None, "lon": None} for i in range(4)]),
        search_transportation=Mock(return_value=[]),
    ))
    monkeypatch.setattr(main.graph_builder.place_search_tools, "tavily_search", Mock(
        tavily_search_transportation=Mock(return_value="Local taxis available"),
    ))
    monkeypatch.setattr(main.graph_builder.currency_converter_tools, "currency_service", Mock())
    monkeypatch.setattr(main.graph_builder.place_search_tools, "geocoder", geocoder or _default_geocoder())


def _plan_a_trip(monkeypatch, client, session_id, days=4):
    monkeypatch.setattr(
        main.graph_builder, "extraction_llm",
        Mock(invoke=Mock(return_value=TripRequestExtraction(destination="Goa", duration_days=days))),
    )
    monkeypatch.setattr(
        main.graph_builder, "synthesis_llm",
        Mock(invoke=Mock(return_value=Mock(content=f"# {days}-Day Goa Trip\n\nEnjoy your trip!"))),
    )
    _patch_tool_services(monkeypatch)
    resp = client.post("/query", json={"question": f"Plan a trip to Goa for {days} days", "session_id": session_id})
    assert resp.status_code == 200
    return resp


# ---------------------------------------------------------------------------
# Create + save (requirement 7): existing response format is unchanged
# ---------------------------------------------------------------------------

def test_fresh_trip_request_persists_a_trip_plan_for_the_session(monkeypatch, isolated_trip_plan_service):
    client, user = register_and_login(main.app)
    resp = _plan_a_trip(monkeypatch, client, "session-create")

    body = resp.json()
    assert set(body.keys()) == {"answer", "session_id"}  # response shape unchanged
    assert "Goa" in body["answer"]

    saved = isolated_trip_plan_service.load_active_trip(user_uuid(user), internal_session_id(user, "session-create"))
    assert saved is not None
    assert "Goa" in saved.request.destination  # resolved to the canonical geocoded name, e.g. "Goa, India"
    assert saved.version == 1


def test_trip_persistence_failure_never_breaks_the_returned_answer(monkeypatch, isolated_trip_plan_service):
    # A save failure (e.g. Postgres unreachable) must degrade silently -
    # the fresh-trip response itself is unaffected.
    monkeypatch.setattr(
        isolated_trip_plan_service, "create_trip", Mock(side_effect=RuntimeError("db unreachable")),
    )
    client, user = register_and_login(main.app)
    resp = _plan_a_trip(monkeypatch, client, "session-db-down")
    assert resp.status_code == 200
    assert "Goa" in resp.json()["answer"]


# ---------------------------------------------------------------------------
# Missing trip state (explicit milestone requirement)
# ---------------------------------------------------------------------------

def test_modification_request_with_no_active_trip_gives_a_clear_answer_not_react(monkeypatch):
    monkeypatch.setattr(
        main.graph_builder, "extraction_llm",
        Mock(invoke=Mock(return_value=TripRequestExtraction(destination=None, duration_days=None))),
    )
    react_invoke = Mock(side_effect=AssertionError("react_app.invoke should NOT be called for a recognized modification request"))
    monkeypatch.setattr(main.react_app, "invoke", react_invoke)

    client, user = register_and_login(main.app)
    resp = client.post("/query", json={"question": "Make Day 3 cheaper", "session_id": "session-no-trip"})

    assert resp.status_code == 200
    body = resp.json()
    assert "no active trip" in body["answer"].lower()
    react_invoke.assert_not_called()


# ---------------------------------------------------------------------------
# Modify Day 3 cheaper - preserves other days, validates, versions
# ---------------------------------------------------------------------------

def test_make_day_cheaper_modifies_only_that_day_and_bumps_version(monkeypatch, isolated_trip_plan_service):
    client, user = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client, "session-modify", days=4)
    before = isolated_trip_plan_service.load_active_trip(user_uuid(user), internal_session_id(user, "session-modify"))

    monkeypatch.setattr(
        main.graph_builder, "extraction_llm",
        Mock(invoke=Mock(return_value=TripRequestExtraction(destination=None, duration_days=None))),
    )
    monkeypatch.setattr(
        main.graph_builder, "synthesis_llm",
        Mock(invoke=Mock(return_value=Mock(content="Updated Day 3 for you."))),
    )
    react_invoke = Mock(side_effect=AssertionError("react_app.invoke should NOT be called for a recognized modification request"))
    monkeypatch.setattr(main.react_app, "invoke", react_invoke)

    resp = client.post("/query", json={"question": "Make Day 3 cheaper", "session_id": "session-modify"})
    assert resp.status_code == 200
    react_invoke.assert_not_called()
    # UX fix: a modification response is a concise change summary built by
    # apply_trip_modification() directly - it must NOT trigger the second
    # (synthesis) LLM call or re-render the full itinerary underneath it.
    main.graph_builder.synthesis_llm.invoke.assert_not_called()
    answer = resp.json()["answer"]
    assert answer.startswith("### Day 3 updated")
    assert "Trip total:" in answer

    after = isolated_trip_plan_service.load_active_trip(user_uuid(user), internal_session_id(user, "session-modify"))
    assert after.version == before.version + 1
    # Other days are byte-for-byte unchanged.
    assert after.days[0] == before.days[0]
    assert after.days[1] == before.days[1]
    assert after.days[3] == before.days[3]


def test_make_day_cheaper_for_a_day_that_does_not_exist_gives_a_clear_message(monkeypatch, isolated_trip_plan_service):
    client, user = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client, "session-badday", days=2)

    monkeypatch.setattr(
        main.graph_builder, "extraction_llm",
        Mock(invoke=Mock(return_value=TripRequestExtraction(destination=None, duration_days=None))),
    )
    resp = client.post("/query", json={"question": "Make Day 9 cheaper", "session_id": "session-badday"})
    assert resp.status_code == 200
    assert "9" in resp.json()["answer"]


# ---------------------------------------------------------------------------
# Remove the restaurant from Day 2 / Add activities to Day 4 / whole trip cheaper
# ---------------------------------------------------------------------------

def test_remove_restaurant_from_day_2(monkeypatch, isolated_trip_plan_service):
    client, user = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client, "session-remove", days=3)
    before = isolated_trip_plan_service.load_active_trip(user_uuid(user), internal_session_id(user, "session-remove"))
    day2_before = next(d for d in before.days if d.day_number == 2)
    assert any(a.place is not None and a.place.category == "restaurant" for a in day2_before.activities), (
        "test setup must give Day 2 a restaurant to meaningfully exercise removal"
    )

    monkeypatch.setattr(
        main.graph_builder, "extraction_llm",
        Mock(invoke=Mock(return_value=TripRequestExtraction(destination=None, duration_days=None))),
    )
    monkeypatch.setattr(main.graph_builder, "synthesis_llm", Mock(invoke=Mock(return_value=Mock(content="Done."))))

    resp = client.post("/query", json={"question": "Remove the restaurant from Day 2", "session_id": "session-remove"})
    assert resp.status_code == 200
    main.graph_builder.synthesis_llm.invoke.assert_not_called()
    assert resp.json()["answer"].startswith("### Day 2 updated")

    after = isolated_trip_plan_service.load_active_trip(user_uuid(user), internal_session_id(user, "session-remove"))
    day2_after = next(d for d in after.days if d.day_number == 2)
    assert all(a.place is None or a.place.category != "restaurant" for a in day2_after.activities)
    assert len(day2_after.activities) == len(day2_before.activities) - 1


def test_add_activities_to_day_4_fetches_new_live_places(monkeypatch, isolated_trip_plan_service):
    client, user = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client, "session-add", days=4)

    monkeypatch.setattr(
        main.graph_builder, "extraction_llm",
        Mock(invoke=Mock(return_value=TripRequestExtraction(destination=None, duration_days=None))),
    )
    monkeypatch.setattr(main.graph_builder, "synthesis_llm", Mock(invoke=Mock(return_value=Mock(content="Done."))))
    monkeypatch.setattr(
        main.graph_builder.place_search_tools, "geoapify_search",
        Mock(search_activities=Mock(return_value=[{"name": "Spice Plantation Tour", "lat": 15.4, "lon": 74.0}])),
    )

    before = isolated_trip_plan_service.load_active_trip(user_uuid(user), internal_session_id(user, "session-add"))
    day4_before_count = len(next(d for d in before.days if d.day_number == 4).activities)

    resp = client.post("/query", json={"question": "Add more activities to Day 4", "session_id": "session-add"})
    assert resp.status_code == 200
    main.graph_builder.synthesis_llm.invoke.assert_not_called()
    assert resp.json()["answer"].startswith("### Day 4 updated")

    after = isolated_trip_plan_service.load_active_trip(user_uuid(user), internal_session_id(user, "session-add"))
    day4_after = next(d for d in after.days if d.day_number == 4)
    assert len(day4_after.activities) > day4_before_count
    assert any(a.title == "Spice Plantation Tour" for a in day4_after.activities)


def test_make_the_whole_trip_cheaper_reduces_the_total_estimate(monkeypatch, isolated_trip_plan_service):
    client, user = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client, "session-cheaper", days=3)
    before = isolated_trip_plan_service.load_active_trip(user_uuid(user), internal_session_id(user, "session-cheaper"))

    monkeypatch.setattr(
        main.graph_builder, "extraction_llm",
        Mock(invoke=Mock(return_value=TripRequestExtraction(destination=None, duration_days=None))),
    )
    monkeypatch.setattr(main.graph_builder, "synthesis_llm", Mock(invoke=Mock(return_value=Mock(content="Done."))))

    resp = client.post("/query", json={"question": "Make the whole trip cheaper", "session_id": "session-cheaper"})
    assert resp.status_code == 200
    main.graph_builder.synthesis_llm.invoke.assert_not_called()
    assert resp.json()["answer"].startswith("### Trip updated")

    after = isolated_trip_plan_service.load_active_trip(user_uuid(user), internal_session_id(user, "session-cheaper"))
    assert after.budget.total_estimated <= before.budget.total_estimated


# ---------------------------------------------------------------------------
# Optimistic/version protection (requirement 12)
# ---------------------------------------------------------------------------

def test_stale_version_conflict_does_not_overwrite_and_answers_clearly(monkeypatch, isolated_trip_plan_service):
    client, user = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client, "session-conflict", days=3)

    monkeypatch.setattr(
        main.graph_builder, "extraction_llm",
        Mock(invoke=Mock(return_value=TripRequestExtraction(destination=None, duration_days=None))),
    )
    monkeypatch.setattr(
        isolated_trip_plan_service, "save_new_version", Mock(side_effect=StaleTripPlanError("trip-id", 1)),
    )

    resp = client.post("/query", json={"question": "Make Day 2 cheaper", "session_id": "session-conflict"})
    assert resp.status_code == 200
    assert "updated" in resp.json()["answer"].lower()


# ---------------------------------------------------------------------------
# Session isolation (requirement 14)
# ---------------------------------------------------------------------------

def test_two_sessions_have_independent_active_trips(monkeypatch, isolated_trip_plan_service):
    client, user = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client, "session-x", days=3)

    monkeypatch.setattr(
        main.graph_builder, "extraction_llm",
        Mock(invoke=Mock(return_value=TripRequestExtraction(destination=None, duration_days=None))),
    )
    react_invoke = Mock(side_effect=AssertionError("react_app.invoke should NOT be called for a recognized modification request"))
    monkeypatch.setattr(main.react_app, "invoke", react_invoke)

    # session-y has never planned a trip - modifying it must say so, and
    # must NOT be able to see or touch session-x's saved trip.
    resp = client.post("/query", json={"question": "Make Day 1 cheaper", "session_id": "session-y"})
    assert resp.status_code == 200
    assert "no active trip" in resp.json()["answer"].lower()

    assert isolated_trip_plan_service.load_active_trip(user_uuid(user), internal_session_id(user, "session-x")) is not None
    assert isolated_trip_plan_service.load_active_trip(user_uuid(user), internal_session_id(user, "session-y")) is None
