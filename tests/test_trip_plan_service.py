"""Tests for services/trip_plan_service.py - the business-logic layer
main.py actually talks to. Uses InMemoryTripPlanRepository (the same
interface the SQL-backed repository satisfies - see
tests/test_trip_plan_repository.py for the persistence layer itself) so
these tests focus purely on TripPlanService's own behavior: stamping
user_id/session_id/version/timestamps on create, and the version-bump-on-
save contract that backs optimistic concurrency control.
"""

import uuid

import pytest

import db.base
from repositories.trip_plan_repository import (
    InMemoryTripPlanRepository,
    SqlAlchemyTripPlanRepository,
    StaleTripPlanError,
)
from schemas.trip import TripDay, TripPlan, TripRequest
from services.trip_plan_service import TripPlanService, build_default_trip_plan_service

USER = uuid.uuid4()
OTHER_USER = uuid.uuid4()


def make_plan(**overrides) -> TripPlan:
    defaults = dict(
        request=TripRequest(destination="Goa", duration_days=3, raw_question="Plan a trip to Goa for 3 days"),
        days=[TripDay(day_number=1), TripDay(day_number=2), TripDay(day_number=3)],
    )
    defaults.update(overrides)
    return TripPlan(**defaults)


@pytest.fixture
def service():
    return TripPlanService(InMemoryTripPlanRepository())


def test_create_trip_stamps_user_id_session_id_and_starts_at_version_one(service):
    plan = make_plan(session_id=None, version=99)  # caller's in-memory version must never leak through
    saved = service.create_trip(USER, "session-1", plan)
    assert saved.user_id == USER
    assert saved.session_id == "session-1"
    assert saved.version == 1


def test_create_trip_then_load_active_trip_round_trips(service):
    plan = make_plan()
    service.create_trip(USER, "session-1", plan)
    loaded = service.load_active_trip(USER, "session-1")
    assert loaded is not None
    assert loaded.request.destination == "Goa"


def test_load_active_trip_returns_none_when_nothing_saved_for_the_session(service):
    assert service.load_active_trip(USER, "session-with-no-trip") is None


def test_session_isolation_at_the_service_layer(service):
    service.create_trip(USER, "session-a", make_plan())
    service.create_trip(
        USER, "session-b",
        make_plan(request=TripRequest(destination="Rome", duration_days=2, raw_question="Plan a trip to Rome for 2 days")),
    )
    assert service.load_active_trip(USER, "session-a").request.destination == "Goa"
    assert service.load_active_trip(USER, "session-b").request.destination == "Rome"


def test_save_new_version_bumps_the_version_and_persists_the_change(service):
    saved = service.create_trip(USER, "session-1", make_plan())
    saved.days[0].activities = []  # a modification would mutate a copy like this
    updated = service.save_new_version(saved, expected_version=1, user_id=USER)
    assert updated.version == 2

    reloaded = service.load_active_trip(USER, "session-1")
    assert reloaded.version == 2


def test_save_new_version_with_a_stale_expected_version_raises(service):
    saved = service.create_trip(USER, "session-1", make_plan())
    service.save_new_version(saved, expected_version=1, user_id=USER)  # advances it to version 2

    with pytest.raises(StaleTripPlanError):
        # A second caller still holding the version-1 copy tries to save.
        service.save_new_version(saved, expected_version=1, user_id=USER)


def test_save_new_version_preserves_unchanged_days():
    service = TripPlanService(InMemoryTripPlanRepository())
    saved = service.create_trip(USER, "session-1", make_plan())
    original_day_2 = saved.days[1].model_copy(deep=True)

    saved.days[0].activities = []  # only day 1 is touched
    updated = service.save_new_version(saved, expected_version=1, user_id=USER)

    assert updated.days[1] == original_day_2
    assert updated.days[2] == saved.days[2]


# ---------------------------------------------------------------------------
# Ownership (AUTHENTICATION, USER OWNERSHIP & SECURE TRIP ACCESS milestone)
# ---------------------------------------------------------------------------

def test_load_active_trip_is_invisible_to_a_different_user(service):
    service.create_trip(USER, "session-1", make_plan())
    assert service.load_active_trip(OTHER_USER, "session-1") is None


def test_save_new_version_by_a_different_user_raises(service):
    saved = service.create_trip(USER, "session-1", make_plan())
    with pytest.raises(StaleTripPlanError):
        service.save_new_version(saved, expected_version=1, user_id=OTHER_USER)


def test_find_trips_by_destination_only_returns_the_calling_users_trips(service):
    service.create_trip(USER, "session-1", make_plan())
    service.create_trip(
        OTHER_USER, "session-2",
        make_plan(request=TripRequest(destination="Goa", duration_days=6, raw_question="Plan a trip to Goa for 6 days")),
    )
    results = service.find_trips_by_destination(USER, "Goa")
    assert len(results) == 1
    assert results[0].user_id == USER


def test_get_trip_by_id_is_invisible_to_a_different_user(service):
    saved = service.create_trip(USER, "session-1", make_plan())
    assert service.get_trip_by_id(saved.id, user_id=OTHER_USER) is None
    assert service.get_trip_by_id(saved.id, user_id=USER) is not None


# ---------------------------------------------------------------------------
# Restart-equivalent persistence: a genuinely NEW TripPlanService/repository
# instance pointed at the SAME underlying store must see exactly what a
# prior instance saved - this is what "survives a FastAPI restart" actually
# means (real-machine-verified manually; this is the automated equivalent).
# ---------------------------------------------------------------------------

def test_trip_survives_a_fresh_service_and_repository_instance_pointed_at_the_same_store():
    from db.base import make_sqlite_session_factory

    # One shared session_factory/engine == "the database" for this test;
    # everything built ON TOP of it (repository, service) is thrown away
    # and rebuilt from scratch, simulating a process restart that
    # reconnects to the same persistent PostgreSQL database.
    session_factory = make_sqlite_session_factory()
    # A real, SQL-backed session_id must be valid UUID text (see
    # repositories/trip_plan_repository.py's GUID column / _as_uuid()) -
    # exactly what services/session_service.ConversationSessionService
    # always hands the service in production. Calling the service directly
    # (bypassing that resolution layer, as this unit test does) must supply
    # one itself.
    session_id = str(uuid.uuid4())

    service_before_restart = TripPlanService(SqlAlchemyTripPlanRepository(session_factory))
    saved = service_before_restart.create_trip(USER, session_id, make_plan())
    service_before_restart.save_new_version(saved.model_copy(deep=True), expected_version=1, user_id=USER)

    # Brand new repository AND service objects - nothing here is the same
    # Python object as above, only the underlying store is shared.
    service_after_restart = TripPlanService(SqlAlchemyTripPlanRepository(session_factory))
    reloaded = service_after_restart.load_active_trip(USER, session_id)

    assert reloaded is not None
    assert reloaded.id == saved.id
    assert reloaded.version == 2
    assert reloaded.request.destination == "Goa"


def test_missing_trip_after_restart_is_none_not_an_error():
    from db.base import make_sqlite_session_factory

    session_factory = make_sqlite_session_factory()
    service = TripPlanService(SqlAlchemyTripPlanRepository(session_factory))
    assert service.load_active_trip(USER, str(uuid.uuid4())) is None


# ---------------------------------------------------------------------------
# build_default_trip_plan_service - startup wiring: real PostgreSQL when
# reachable, in-memory fallback otherwise, NEVER raising either way (see the
# function's own docstring for why: persistence is additive, its own
# unavailability must never prevent the app from starting).
# ---------------------------------------------------------------------------

def test_build_default_service_uses_in_memory_repository_when_database_url_unset(monkeypatch):
    monkeypatch.setattr(db.base, "get_database_url", lambda: None)
    service = build_default_trip_plan_service()
    assert isinstance(service._repository, InMemoryTripPlanRepository)


def test_build_default_service_falls_back_to_in_memory_when_the_database_is_unreachable(monkeypatch):
    # DATABASE_URL IS set, but the connection attempt at startup fails
    # (e.g. Postgres isn't running locally) - must degrade silently to the
    # in-memory repository, never raise and break app startup.
    monkeypatch.setattr(db.base, "get_database_url", lambda: "postgresql+psycopg2://bad:bad@localhost:1/bad")

    def _broken_session_factory():
        raise RuntimeError("could not connect to server")

    monkeypatch.setattr(db.base, "get_session_factory", _broken_session_factory)
    service = build_default_trip_plan_service()
    assert isinstance(service._repository, InMemoryTripPlanRepository)


def test_build_default_service_uses_the_real_repository_when_the_database_is_reachable(monkeypatch):
    from db.base import make_sqlite_session_factory

    monkeypatch.setattr(db.base, "get_database_url", lambda: "sqlite:///:memory: (fake, for this test)")
    monkeypatch.setattr(db.base, "get_session_factory", make_sqlite_session_factory)
    service = build_default_trip_plan_service()
    assert isinstance(service._repository, SqlAlchemyTripPlanRepository)
