"""Regression tests for the routing-order fix + new itinerary-retrieval path.

Real-machine finding (issue 1): a recognized modification request ("Make
Day 1 cheaper") was still paying for a structured-extraction LLM call
before being recognized, because main.py's old routing called
_try_deterministic_pipeline() (which ALWAYS makes that call, see
Agent/deterministic_planner.extract_trip_request) BEFORE checking
match_trip_modification() at all - even though the modification matcher is
plain regex and could have run first for free. On the user's real machine
this cost ~16s (Groq 400 -> Ollama connection refused -> Gemini succeeds)
before the modification even started.

The fix: main.py now checks match_trip_modification() and the new
match_itinerary_retrieval() BEFORE calling _try_deterministic_pipeline() at
all, so a recognized modification or retrieval request never triggers
structured extraction, the synthesis LLM, or any tool-calling LLM - only
deterministic code + the TripPlan repository/service.

These tests assert this via the SAME real /query FastAPI route (TestClient)
used by every other end-to-end routing test in this project, verifying the
actual RunMetrics.llm_calls the request produced (captured via the
"request_id=%s metrics=%s" log line - see tests/test_query_routing.py's
test_metrics_provider_used_reflects_the_fallback_that_actually_served_the_call
for the same pattern) rather than just checking the answer text - a passing
answer with a hidden extra LLM call would NOT satisfy issue 1's requirement.
"""

from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import main
from tests.conftest import internal_session_id, register_and_login, user_uuid
from db.base import Base
from repositories.trip_plan_repository import (
    InMemoryTripPlanRepository,
    SqlAlchemyTripPlanRepository,
)
from schemas.trip import TripRequestExtraction
from services.trip_plan_service import TripPlanService


def _shared_sqlite_session_factory() -> sessionmaker:
    """Like db.base.make_sqlite_session_factory(), but usable from more
    than one thread against the SAME in-memory database - required here
    because FastAPI runs each sync `def` /query route in a worker thread
    pool (see main.py's own comment on this), so a TestClient request runs
    on a DIFFERENT thread than the one that built this session_factory.
    Plain `sqlite:///:memory:` defaults to SQLAlchemy's SingletonThreadPool,
    which hands each thread its OWN separate (and therefore empty) in-memory
    database - StaticPool + check_same_thread=False shares the one
    connection across every thread instead, which is what actually
    exercises "the SQL-backed repository through the real /query route"
    rather than silently hitting a second, table-less database.
    """
    from db import models  # noqa: F401  (registers TripPlanRecord on Base.metadata)

    engine = create_engine(
        "sqlite:///:memory:", future=True, poolclass=StaticPool, connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False, future=True)


@pytest.fixture(autouse=True)
def isolated_trip_plan_service(monkeypatch):
    """Every test gets its own empty in-memory trip store by default - a
    couple of tests (PostgreSQL-equivalent persistence, restart-equivalent
    reload) explicitly swap in a SQL-backed one instead."""
    service = TripPlanService(InMemoryTripPlanRepository())
    monkeypatch.setattr(main, "trip_plan_service", service)
    return service


@pytest.fixture(autouse=True)
def bypass_rate_limiting(monkeypatch):
    """This file's tests each make 2+ /query requests against the SAME
    shared, module-level, in-process rate limiter every other test file's
    requests also count against - see
    tests/test_query_routing_trip_modification.py's identical fixture for
    why this file bypasses it rather than risk a 429."""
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


def _capture_metrics(monkeypatch):
    """Returns a dict that `["fields"]` will hold the actual RunMetrics.
    as_log_fields() dict for the NEXT /query call made after this is
    installed - same pattern as
    tests/test_query_routing.py's provider_used test."""
    captured = {}
    original_info = main.logger.info

    def capturing_info(msg, *args, **kwargs):
        if isinstance(msg, str) and msg == "request_id=%s metrics=%s" and len(args) == 2:
            captured["fields"] = args[1]
        return original_info(msg, *args, **kwargs)

    monkeypatch.setattr(main.logger, "info", capturing_info)
    return captured


def _explosive_extraction_llm():
    """A structured-extraction LLM mock that FAILS the test if it's ever
    invoked - the strongest possible assertion that a recognized
    modification/retrieval request skips structured extraction entirely,
    not just that it happens to produce llm_calls == 0 by coincidence."""
    return Mock(invoke=Mock(side_effect=AssertionError(
        "extraction_llm.invoke should NOT be called for a recognized modification/retrieval request"
    )))


def _explosive_react():
    return Mock(side_effect=AssertionError(
        "react_app.invoke should NOT be called for a recognized modification/retrieval request"
    ))


# ---------------------------------------------------------------------------
# Issue 1 - modification requests bypass structured extraction entirely
# (required tests 1-4)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("question, day", [
    ("Make Day 1 cheaper", 1),
    ("Make Day 2 cheaper", 2),
])
def test_make_day_cheaper_uses_zero_llm_calls(monkeypatch, isolated_trip_plan_service, question, day):
    client, user = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client, "session-bypass-day", days=4)

    # If structured extraction (or ReAct) were invoked, these would raise -
    # not just be silently uncounted.
    monkeypatch.setattr(main.graph_builder, "extraction_llm", _explosive_extraction_llm())
    monkeypatch.setattr(main.react_app, "invoke", _explosive_react())
    metrics = _capture_metrics(monkeypatch)

    resp = client.post("/query", json={"question": question, "session_id": "session-bypass-day"})
    assert resp.status_code == 200
    assert resp.json()["answer"].startswith(f"### Day {day} updated")

    assert metrics["fields"]["path"] == "modification"
    assert metrics["fields"]["llm_calls"] == 0


def test_remove_restaurant_uses_zero_llm_calls(monkeypatch, isolated_trip_plan_service):
    client, user = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client, "session-bypass-remove", days=3)

    monkeypatch.setattr(main.graph_builder, "extraction_llm", _explosive_extraction_llm())
    monkeypatch.setattr(main.react_app, "invoke", _explosive_react())
    metrics = _capture_metrics(monkeypatch)

    resp = client.post("/query", json={"question": "Remove the restaurant from Day 1", "session_id": "session-bypass-remove"})
    assert resp.status_code == 200
    assert resp.json()["answer"].startswith("### Day 1 updated")

    assert metrics["fields"]["path"] == "modification"
    assert metrics["fields"]["llm_calls"] == 0


def test_make_whole_trip_cheaper_uses_zero_llm_calls(monkeypatch, isolated_trip_plan_service):
    client, user = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client, "session-bypass-trip", days=3)

    monkeypatch.setattr(main.graph_builder, "extraction_llm", _explosive_extraction_llm())
    monkeypatch.setattr(main.react_app, "invoke", _explosive_react())
    metrics = _capture_metrics(monkeypatch)

    resp = client.post("/query", json={"question": "Make the whole trip cheaper", "session_id": "session-bypass-trip"})
    assert resp.status_code == 200
    assert resp.json()["answer"].startswith("### Trip updated")

    assert metrics["fields"]["path"] == "modification"
    assert metrics["fields"]["llm_calls"] == 0


def test_add_activities_uses_zero_llm_calls_but_still_makes_its_one_genuine_tool_call(monkeypatch, isolated_trip_plan_service):
    # Bonus coverage beyond the required 4: "add activities" is the one
    # modification kind that legitimately needs a live Geoapify call (there's
    # no other way to get NEW candidate places) - the fix must not remove
    # that, it only removes the unnecessary LLM calls. tool_calls > 0 here is
    # correct and expected; llm_calls must still be 0.
    client, user = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client, "session-bypass-add", days=4)

    monkeypatch.setattr(main.graph_builder, "extraction_llm", _explosive_extraction_llm())
    monkeypatch.setattr(main.react_app, "invoke", _explosive_react())
    monkeypatch.setattr(
        main.graph_builder.place_search_tools, "geoapify_search",
        Mock(search_activities=Mock(return_value=[{"name": "Spice Plantation Tour", "lat": 15.4, "lon": 74.0}])),
    )
    metrics = _capture_metrics(monkeypatch)

    resp = client.post("/query", json={"question": "Add more activities to Day 4", "session_id": "session-bypass-add"})
    assert resp.status_code == 200
    assert resp.json()["answer"].startswith("### Day 4 updated")

    assert metrics["fields"]["path"] == "modification"
    assert metrics["fields"]["llm_calls"] == 0
    assert metrics["fields"]["tool_calls"] >= 1


# ---------------------------------------------------------------------------
# Issue 2 - existing-trip itinerary retrieval (required tests 5-8)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("question", [
    "show my itinerary",
    "give me the updated itinerary",
    "show my current trip",
])
def test_itinerary_retrieval_phrasings_use_zero_llm_calls(monkeypatch, isolated_trip_plan_service, question):
    client, user = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client, "session-retrieve", days=2)

    monkeypatch.setattr(main.graph_builder, "extraction_llm", _explosive_extraction_llm())
    monkeypatch.setattr(main.graph_builder, "synthesis_llm", Mock(invoke=Mock(side_effect=AssertionError(
        "synthesis_llm.invoke should NOT be called for itinerary retrieval"
    ))))
    monkeypatch.setattr(main.react_app, "invoke", _explosive_react())
    metrics = _capture_metrics(monkeypatch)

    resp = client.post("/query", json={"question": question, "session_id": "session-retrieve"})
    assert resp.status_code == 200
    answer = resp.json()["answer"]
    # The persisted trip's actual content is present - a real render of the
    # saved plan, not a canned "here's your trip" placeholder.
    assert "Day 1" in answer
    assert "Day 2" in answer

    assert metrics["fields"]["path"] == "itinerary_retrieval"
    assert metrics["fields"]["llm_calls"] == 0
    assert metrics["fields"]["tool_calls"] == 0


def test_no_active_trip_itinerary_retrieval_gives_a_clear_message_zero_llm_calls(monkeypatch, isolated_trip_plan_service):
    monkeypatch.setattr(main.graph_builder, "extraction_llm", _explosive_extraction_llm())
    monkeypatch.setattr(main.react_app, "invoke", _explosive_react())
    metrics = _capture_metrics(monkeypatch)

    client, user = register_and_login(main.app)
    resp = client.post("/query", json={"question": "show my itinerary", "session_id": "session-no-trip-yet"})
    assert resp.status_code == 200
    answer = resp.json()["answer"]
    assert "No active trip found for this conversation" in answer
    assert "plan a trip first" in answer.lower()

    assert metrics["fields"]["path"] == "itinerary_retrieval"
    assert metrics["fields"]["llm_calls"] == 0
    assert metrics["fields"]["tool_calls"] == 0


# ---------------------------------------------------------------------------
# Required test 9 - a genuinely unsupported follow-up still reaches ReAct
# ---------------------------------------------------------------------------

def test_unsupported_follow_up_still_falls_through_to_react(monkeypatch, isolated_trip_plan_service):
    # Doesn't match trip modification OR itinerary retrieval OR a fresh
    # trip - the routing-order fix must not have made this MORE aggressive
    # about intercepting messages, only faster for the ones it already
    # recognized.
    monkeypatch.setattr(
        main.graph_builder, "extraction_llm",
        Mock(invoke=Mock(return_value=TripRequestExtraction(destination=None, duration_days=None))),
    )
    fake_output = {"messages": [Mock(content="Sure, let's swap that for a different city.")]}
    react_invoke = Mock(return_value=fake_output)
    monkeypatch.setattr(main.react_app, "invoke", react_invoke)
    metrics = _capture_metrics(monkeypatch)

    client, user = register_and_login(main.app)
    resp = client.post("/query", json={"question": "actually can we swap it for a different city instead", "session_id": "session-followup"})

    assert resp.status_code == 200
    assert resp.json()["answer"] == "Sure, let's swap that for a different city."
    react_invoke.assert_called_once()
    assert metrics["fields"]["path"] == "react"


# ---------------------------------------------------------------------------
# Required test 10 - fresh trip creation is unaffected by the reordering
# ---------------------------------------------------------------------------

def test_fresh_trip_request_still_uses_the_deterministic_pipeline(monkeypatch, isolated_trip_plan_service):
    client, user = register_and_login(main.app)
    react_invoke = _explosive_react()
    monkeypatch.setattr(main.react_app, "invoke", react_invoke)

    resp = _plan_a_trip(monkeypatch, client, "session-fresh", days=4)
    assert "Goa" in resp.json()["answer"]
    main.graph_builder.extraction_llm.invoke.assert_called_once()  # structured extraction DID run - this is a fresh trip
    react_invoke.assert_not_called()

    saved = isolated_trip_plan_service.load_active_trip(user_uuid(user), internal_session_id(user, "session-fresh"))
    assert saved is not None
    assert saved.version == 1


# ---------------------------------------------------------------------------
# Required test 11 - PostgreSQL-equivalent (SQL-backed) persistence remains
# intact for both modification and retrieval
# ---------------------------------------------------------------------------

def test_sql_backed_persistence_remains_intact_for_modification_and_retrieval(monkeypatch):
    session_factory = _shared_sqlite_session_factory()
    service = TripPlanService(SqlAlchemyTripPlanRepository(session_factory))
    monkeypatch.setattr(main, "trip_plan_service", service)

    client, user = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client, "session-sql", days=3)

    monkeypatch.setattr(main.graph_builder, "extraction_llm", _explosive_extraction_llm())
    resp = client.post("/query", json={"question": "Make Day 1 cheaper", "session_id": "session-sql"})
    assert resp.status_code == 200
    assert resp.json()["answer"].startswith("### Day 1 updated")

    reloaded = service.load_active_trip(user_uuid(user), internal_session_id(user, "session-sql"))
    assert reloaded.version == 2

    resp2 = client.post("/query", json={"question": "show my itinerary", "session_id": "session-sql"})
    assert resp2.status_code == 200
    assert "Day 1" in resp2.json()["answer"]


# ---------------------------------------------------------------------------
# Required tests 12/13 - FastAPI-restart-equivalent: a brand new
# TripPlanService/repository pair pointed at the SAME underlying store
# picks up exactly what a prior pair saved (see
# tests/test_trip_plan_service.py for the same pattern at the service-layer
# unit-test level; this is the /query end-to-end equivalent).
# ---------------------------------------------------------------------------

def test_restart_then_show_itinerary_loads_from_the_persisted_store(monkeypatch):
    session_factory = _shared_sqlite_session_factory()
    service_before_restart = TripPlanService(SqlAlchemyTripPlanRepository(session_factory))
    monkeypatch.setattr(main, "trip_plan_service", service_before_restart)

    client, user = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client, "session-restart-show", days=2)

    # Simulate a FastAPI restart: brand new service AND repository objects,
    # same underlying store.
    service_after_restart = TripPlanService(SqlAlchemyTripPlanRepository(session_factory))
    monkeypatch.setattr(main, "trip_plan_service", service_after_restart)
    monkeypatch.setattr(main.graph_builder, "extraction_llm", _explosive_extraction_llm())
    monkeypatch.setattr(main.react_app, "invoke", _explosive_react())
    metrics = _capture_metrics(monkeypatch)

    resp = client.post("/query", json={"question": "show my itinerary", "session_id": "session-restart-show"})
    assert resp.status_code == 200
    answer = resp.json()["answer"]
    assert "Day 1" in answer
    assert "Day 2" in answer
    assert metrics["fields"]["llm_calls"] == 0


def test_restart_then_make_day_cheaper_modifies_the_persisted_trip(monkeypatch):
    session_factory = _shared_sqlite_session_factory()
    service_before_restart = TripPlanService(SqlAlchemyTripPlanRepository(session_factory))
    monkeypatch.setattr(main, "trip_plan_service", service_before_restart)

    client, user = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client, "session-restart-modify", days=3)

    service_after_restart = TripPlanService(SqlAlchemyTripPlanRepository(session_factory))
    monkeypatch.setattr(main, "trip_plan_service", service_after_restart)
    monkeypatch.setattr(main.graph_builder, "extraction_llm", _explosive_extraction_llm())
    monkeypatch.setattr(main.react_app, "invoke", _explosive_react())
    metrics = _capture_metrics(monkeypatch)

    resp = client.post("/query", json={"question": "Make Day 2 cheaper", "session_id": "session-restart-modify"})
    assert resp.status_code == 200
    assert resp.json()["answer"].startswith("### Day 2 updated")
    assert metrics["fields"]["llm_calls"] == 0

    reloaded = service_after_restart.load_active_trip(user_uuid(user), internal_session_id(user, "session-restart-modify"))
    assert reloaded.version == 2
