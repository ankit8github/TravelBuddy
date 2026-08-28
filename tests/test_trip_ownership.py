"""AUTHENTICATION, USER OWNERSHIP & SECURE TRIP ACCESS milestone - the
OWNERSHIP half (required tests 9-16, the ownership-focused parts of 21-25,
and the session-lifecycle tests 26-30).

Every test here goes through the REAL /query route (TestClient) with REAL
/auth/register-issued cookies for one or two distinct users - no mocking of
auth_service, conversation_session_service, or trip_plan_service. This is
what actually proves "user B cannot access user A's trip" rather than
proving it only at some internal layer while main.py's wiring could still
have a hole.
"""

from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

import main
from repositories.trip_plan_repository import InMemoryTripPlanRepository
from schemas.trip import TripRequestExtraction
from services.trip_plan_service import TripPlanService
from tests.conftest import internal_session_id, register_and_login, user_uuid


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


# ---------------------------------------------------------------------------
# 9. user A can create trip / 10. user A can retrieve own trip
# ---------------------------------------------------------------------------

def test_user_can_create_and_then_retrieve_their_own_trip(monkeypatch):
    client, user = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client, "session-a1", destination="Goa")

    resp = client.post("/query", json={"question": "show my itinerary", "session_id": "session-a1"})
    assert resp.status_code == 200
    assert "Goa" in resp.json()["answer"]


# ---------------------------------------------------------------------------
# 11. user B cannot retrieve user A's trip
# ---------------------------------------------------------------------------

def test_user_b_retrieving_their_own_empty_session_never_sees_user_as_trip(monkeypatch):
    client_a, _ = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client_a, "session-a2", destination="Goa")

    client_b, _ = register_and_login(main.app)
    resp = client_b.post("/query", json={"question": "show my itinerary", "session_id": "session-a2"})
    assert resp.status_code == 200
    # Same LABEL "session-a2", but the label is namespaced per-user (see
    # services/session_service.py) - user B gets their OWN, empty session,
    # never user A's trip.
    assert "No active trip found" in resp.json()["answer"]


# ---------------------------------------------------------------------------
# 12. user B cannot modify user A's trip / 25. another user cannot modify
# ---------------------------------------------------------------------------

def test_user_b_cannot_modify_user_as_trip_via_a_shared_label(monkeypatch):
    client_a, _ = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client_a, "session-shared-label", destination="Goa")

    client_b, _ = register_and_login(main.app)
    resp = client_b.post("/query", json={"question": "Make Day 1 cheaper", "session_id": "session-shared-label"})
    assert resp.status_code == 200
    assert "no active trip" in resp.json()["answer"].lower()

    # User A's trip is completely unaffected.
    check = client_a.post("/query", json={"question": "show my itinerary", "session_id": "session-shared-label"})
    assert "Goa" in check.json()["answer"]


def test_user_b_cannot_modify_user_as_trip_via_a_real_session_id(monkeypatch):
    client_a, _ = register_and_login(main.app)
    resp_a = _plan_a_trip(monkeypatch, client_a, None, destination="Goa")
    real_session_id = resp_a.json()["session_id"]

    client_b, _ = register_and_login(main.app)
    resp_b = client_b.post("/query", json={"question": "Make Day 1 cheaper", "session_id": real_session_id})
    assert resp_b.status_code == 403


# ---------------------------------------------------------------------------
# 13. user B cannot use user A's session_id / 30. cross-user session access
# rejected
# ---------------------------------------------------------------------------

def test_user_b_using_user_as_real_session_id_is_rejected(monkeypatch):
    client_a, _ = register_and_login(main.app)
    resp_a = _plan_a_trip(monkeypatch, client_a, None, destination="Goa")
    real_session_id = resp_a.json()["session_id"]

    client_b, _ = register_and_login(main.app)
    resp_b = client_b.post("/query", json={"question": "show my itinerary", "session_id": real_session_id})
    assert resp_b.status_code == 403
    assert resp_b.json()["error"]["code"] == "forbidden_session"

    # User A can still use their own session_id completely normally.
    resp_a2 = client_a.post("/query", json={"question": "show my itinerary", "session_id": real_session_id})
    assert resp_a2.status_code == 200
    assert "Goa" in resp_a2.json()["answer"]


# ---------------------------------------------------------------------------
# 14. user A can have multiple sessions / 27. New Trip creates a new
# session / 28. old trip remains in database
# ---------------------------------------------------------------------------

def test_user_can_have_multiple_independent_sessions_and_old_trips_remain(monkeypatch):
    client, _ = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client, "session-one", destination="Goa")
    _plan_a_trip(monkeypatch, client, "session-two", destination="Manali")  # "New trip" - a fresh session

    goa_answer = client.post("/query", json={"question": "show my itinerary", "session_id": "session-one"})
    manali_answer = client.post("/query", json={"question": "show my itinerary", "session_id": "session-two"})

    assert "Goa" in goa_answer.json()["answer"]
    assert "Manali" in manali_answer.json()["answer"]
    # Planning the second trip did NOT touch/delete the first session's data.
    assert "Manali" not in goa_answer.json()["answer"]


# ---------------------------------------------------------------------------
# 15. user A can have multiple trips / 16. user B can independently have a
# Goa trip
# ---------------------------------------------------------------------------

def test_user_can_have_multiple_trips_and_another_user_independently_has_the_same_destination(monkeypatch):
    client_a, user_a = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client_a, "a-goa", destination="Goa")
    _plan_a_trip(monkeypatch, client_a, "a-delhi", destination="Delhi")

    client_b, user_b = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client_b, "b-goa", destination="Goa")

    a_trips = main.trip_plan_service.find_trips_by_destination(user_uuid(user_a), "Goa")
    b_trips = main.trip_plan_service.find_trips_by_destination(user_uuid(user_b), "Goa")

    assert len(a_trips) == 1
    assert len(b_trips) == 1
    assert a_trips[0].id != b_trips[0].id
    assert a_trips[0].user_id == user_uuid(user_a)
    assert b_trips[0].user_id == user_uuid(user_b)

    a_all = main.trip_plan_service.find_trips_by_destination(user_uuid(user_a))
    destinations = {t.request.destination for t in a_all}
    assert len(a_all) == 2
    assert any("Goa" in d for d in destinations)
    assert any("Delhi" in d for d in destinations)


# ---------------------------------------------------------------------------
# 21/22/24. user can modify their own Day 1 and Day 3, version increments
# ---------------------------------------------------------------------------

def test_user_can_modify_their_own_day_1_and_version_increments(monkeypatch):
    client, user = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client, "session-modify-1", destination="Goa", days=4)
    before = main.trip_plan_service.load_active_trip(user_uuid(user), internal_session_id(user, "session-modify-1"))

    monkeypatch.setattr(main.graph_builder, "extraction_llm", Mock(invoke=Mock(
        return_value=TripRequestExtraction(destination=None, duration_days=None),
    )))
    resp = client.post("/query", json={"question": "Make Day 1 cheaper", "session_id": "session-modify-1"})
    assert resp.status_code == 200
    assert resp.json()["answer"].startswith("### Day 1 updated")

    after = main.trip_plan_service.load_active_trip(user_uuid(user), internal_session_id(user, "session-modify-1"))
    assert after.version == before.version + 1


def test_user_can_modify_their_own_day_3(monkeypatch):
    client, user = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client, "session-modify-3", destination="Goa", days=4)

    monkeypatch.setattr(main.graph_builder, "extraction_llm", Mock(invoke=Mock(
        return_value=TripRequestExtraction(destination=None, duration_days=None),
    )))
    resp = client.post("/query", json={"question": "Make Day 3 cheaper", "session_id": "session-modify-3"})
    assert resp.status_code == 200
    assert resp.json()["answer"].startswith("### Day 3 updated")


# ---------------------------------------------------------------------------
# 23. modification survives backend restart
# ---------------------------------------------------------------------------

def test_modification_survives_a_simulated_backend_restart(monkeypatch):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from db.base import Base
    from repositories.trip_plan_repository import SqlAlchemyTripPlanRepository

    from db import models  # noqa: F401

    engine = create_engine("sqlite:///:memory:", future=True, poolclass=StaticPool, connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, expire_on_commit=False, future=True)

    service_before = TripPlanService(SqlAlchemyTripPlanRepository(session_factory))
    monkeypatch.setattr(main, "trip_plan_service", service_before)

    client, user = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client, "session-restart-own", destination="Goa", days=3)

    # Simulate a restart: brand new service/repository objects, same store.
    service_after = TripPlanService(SqlAlchemyTripPlanRepository(session_factory))
    monkeypatch.setattr(main, "trip_plan_service", service_after)
    monkeypatch.setattr(main.graph_builder, "extraction_llm", Mock(invoke=Mock(
        return_value=TripRequestExtraction(destination=None, duration_days=None),
    )))

    resp = client.post("/query", json={"question": "Make Day 2 cheaper", "session_id": "session-restart-own"})
    assert resp.status_code == 200
    assert resp.json()["answer"].startswith("### Day 2 updated")

    reloaded = service_after.load_active_trip(user_uuid(user), internal_session_id(user, "session-restart-own"))
    assert reloaded.version == 2


# ---------------------------------------------------------------------------
# 26. refresh/reinitialize frontend preserves current conversation
# ---------------------------------------------------------------------------

def test_a_new_client_holding_only_the_auth_cookie_recovers_identity_and_conversation(monkeypatch):
    # Simulates a page refresh: the frontend's in-memory JS state (which
    # TestClient instance made the earlier calls) is gone, but the
    # HttpOnly auth cookie survives (real browsers keep cookies across a
    # refresh) - see the milestone's section 10 requirement this directly
    # verifies at the backend level.
    client, user = register_and_login(main.app)
    _plan_a_trip(monkeypatch, client, "session-refresh", destination="Goa")

    auth_token = client.cookies.get(main.AUTH_COOKIE_NAME)
    assert auth_token

    fresh_client = TestClient(main.app)
    fresh_client.cookies.set(main.AUTH_COOKIE_NAME, auth_token)

    me = fresh_client.get("/auth/me")
    assert me.status_code == 200
    assert me.json()["id"] == user["id"]

    resp = fresh_client.post("/query", json={"question": "show my itinerary", "session_id": "session-refresh"})
    assert resp.status_code == 200
    assert "Goa" in resp.json()["answer"]


# ---------------------------------------------------------------------------
# 29. session belongs to exactly one user
# ---------------------------------------------------------------------------

def test_a_session_id_always_belongs_to_exactly_one_user():
    from services.session_service import ForeignSessionError
    from tests.conftest import register_and_login, user_uuid

    _, user_a = register_and_login(main.app)
    _, user_b = register_and_login(main.app)

    user_a_id = user_uuid(user_a)
    user_b_id = user_uuid(user_b)

    session_id = main.conversation_session_service.resolve(user_a_id, None)

    # The actual owner can resolve the session again.
    assert (
        main.conversation_session_service.resolve(user_a_id, session_id)
        == session_id
    )

    # Another authenticated user cannot take ownership of it.
    with pytest.raises(ForeignSessionError):
        main.conversation_session_service.resolve(user_b_id, session_id)
