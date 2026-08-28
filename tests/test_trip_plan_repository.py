"""Tests for repositories/trip_plan_repository.py.

SqlAlchemyTripPlanRepository is tested against a real, throwaway in-memory
SQLite database (db.base.make_sqlite_session_factory) using the SAME ORM
model and SAME repository code that runs against real PostgreSQL in
production - this is a real integration test of the persistence layer, not
a mock of it. InMemoryTripPlanRepository (the DATABASE_URL-not-configured
fallback) is tested separately for behavioral parity with the SQL-backed
implementation, since main.py must be able to use either one
interchangeably.

AUTHENTICATION, USER OWNERSHIP & SECURE TRIP ACCESS milestone: every plan
now carries a `user_id`, and every repository method that touches a
specific trip takes `user_id` as an ownership filter - see this module's
own "ownership" section below for the tests that lock in the actual
security-relevant behavior (a trip belonging to one user is invisible to,
and unmodifiable by, another).
"""

import uuid

import pytest

from db.base import make_sqlite_session_factory
from repositories.trip_plan_repository import (
    InMemoryTripPlanRepository,
    SqlAlchemyTripPlanRepository,
    StaleTripPlanError,
)
from schemas.trip import TripDay, TripPlan, TripRequest

USER_A = uuid.uuid4()
USER_B = uuid.uuid4()


def make_plan(session_id=None, user_id=USER_A, **overrides) -> TripPlan:
    defaults = dict(
        request=TripRequest(destination="Goa", duration_days=3, raw_question="Plan a trip to Goa for 3 days"),
        days=[TripDay(day_number=1), TripDay(day_number=2), TripDay(day_number=3)],
        session_id=session_id or str(uuid.uuid4()),
        user_id=user_id,
    )
    defaults.update(overrides)
    return TripPlan(**defaults)


@pytest.fixture(params=["sqlalchemy_sqlite", "in_memory"])
def repository(request):
    """Both repository implementations must satisfy the exact same
    contract - every test in this file runs against both."""
    if request.param == "sqlalchemy_sqlite":
        return SqlAlchemyTripPlanRepository(make_sqlite_session_factory())
    return InMemoryTripPlanRepository()


# ---------------------------------------------------------------------------
# create / get_active_for_session
# ---------------------------------------------------------------------------

def test_create_then_load_active_round_trips_the_plan(repository):
    plan = make_plan()
    repository.create(plan)

    loaded = repository.get_active_for_session(USER_A, plan.session_id)
    assert loaded is not None
    assert loaded.id == plan.id
    assert loaded.request.destination == "Goa"
    assert len(loaded.days) == 3


def test_no_active_trip_for_an_unknown_session(repository):
    assert repository.get_active_for_session(USER_A, str(uuid.uuid4())) is None


def test_session_isolation_two_sessions_never_see_each_others_trip(repository):
    session_a, session_b = str(uuid.uuid4()), str(uuid.uuid4())
    plan_a = make_plan(session_id=session_a)
    plan_b = make_plan(session_id=session_b, request=TripRequest(destination="Paris", duration_days=2, raw_question="Plan a trip to Paris for 2 days"))
    repository.create(plan_a)
    repository.create(plan_b)

    loaded_a = repository.get_active_for_session(USER_A, session_a)
    loaded_b = repository.get_active_for_session(USER_A, session_b)
    assert loaded_a.request.destination == "Goa"
    assert loaded_b.request.destination == "Paris"
    assert loaded_a.id != loaded_b.id


def test_creating_a_new_trip_for_a_session_supersedes_the_old_active_trip(repository):
    session_id = str(uuid.uuid4())
    first = make_plan(session_id=session_id)
    repository.create(first)
    second = make_plan(session_id=session_id, request=TripRequest(destination="Tokyo", duration_days=4, raw_question="Plan a trip to Tokyo for 4 days"))
    repository.create(second)

    loaded = repository.get_active_for_session(USER_A, session_id)
    assert loaded.id == second.id
    assert loaded.request.destination == "Tokyo"


def test_get_by_id_finds_a_plan_regardless_of_active_state(repository):
    plan = make_plan()
    repository.create(plan)
    found = repository.get_by_id(plan.id, USER_A)
    assert found is not None
    assert found.id == plan.id


def test_get_by_id_returns_none_for_unknown_id():
    repo = InMemoryTripPlanRepository()
    assert repo.get_by_id(uuid.uuid4(), USER_A) is None


# ---------------------------------------------------------------------------
# Ownership - the AUTHENTICATION, USER OWNERSHIP & SECURE TRIP ACCESS
# milestone's central requirement: a trip belonging to one user must be
# completely invisible to, and unmodifiable by, another - not just
# "filtered out of a list", but returning exactly what "doesn't exist"
# looks like (see this module's own docstring on why get_by_id/
# get_active_for_session return None, and update() raises the SAME
# StaleTripPlanError, for a cross-user access attempt).
# ---------------------------------------------------------------------------

def test_get_active_for_session_returns_none_for_a_different_users_session(repository):
    plan = make_plan(user_id=USER_A)
    repository.create(plan)

    assert repository.get_active_for_session(USER_B, plan.session_id) is None
    # ... but the real owner still sees it fine.
    assert repository.get_active_for_session(USER_A, plan.session_id) is not None


def test_get_by_id_returns_none_for_a_different_users_trip(repository):
    plan = make_plan(user_id=USER_A)
    repository.create(plan)

    assert repository.get_by_id(plan.id, USER_B) is None
    assert repository.get_by_id(plan.id, USER_A) is not None


def test_update_by_a_different_user_raises_and_does_not_overwrite(repository):
    plan = make_plan(user_id=USER_A)
    repository.create(plan)

    with pytest.raises(StaleTripPlanError):
        repository.update(plan.model_copy(update={"version": 2}), expected_version=1, user_id=USER_B)

    # Untouched - the rejected cross-user write never applied.
    loaded = repository.get_active_for_session(USER_A, plan.session_id)
    assert loaded.version == 1


def test_list_active_trips_for_user_never_returns_another_users_trips(repository):
    plan_a = make_plan(user_id=USER_A)
    plan_b = make_plan(user_id=USER_B, request=TripRequest(destination="Goa", duration_days=5, raw_question="Plan a trip to Goa for 5 days"))
    repository.create(plan_a)
    repository.create(plan_b)

    results = repository.list_active_trips_for_user(USER_A)
    assert [p.id for p in results] == [plan_a.id]


def test_list_active_trips_for_user_filters_by_destination_case_insensitively(repository):
    goa_trip = make_plan(user_id=USER_A)
    delhi_trip = make_plan(
        user_id=USER_A,
        request=TripRequest(destination="Delhi", duration_days=2, raw_question="Plan a trip to Delhi for 2 days"),
    )
    repository.create(goa_trip)
    repository.create(delhi_trip)

    results = repository.list_active_trips_for_user(USER_A, destination_contains="goa")
    assert [p.id for p in results] == [goa_trip.id]


def test_list_active_trips_for_user_returns_multiple_matches_for_disambiguation(repository):
    first = make_plan(user_id=USER_A)
    second = make_plan(user_id=USER_A, request=TripRequest(destination="Goa", duration_days=7, raw_question="Plan a trip to Goa for 7 days"))
    repository.create(first)
    repository.create(second)

    results = repository.list_active_trips_for_user(USER_A, destination_contains="Goa")
    assert {p.id for p in results} == {first.id, second.id}


# ---------------------------------------------------------------------------
# update - optimistic concurrency control
# ---------------------------------------------------------------------------

def test_update_with_the_correct_expected_version_succeeds(repository):
    plan = make_plan()
    repository.create(plan)

    updated = plan.model_copy(update={"version": 2})
    updated.days[0].activities = []
    repository.update(updated, expected_version=1, user_id=USER_A)

    loaded = repository.get_active_for_session(USER_A, plan.session_id)
    assert loaded.version == 2


def test_update_with_a_stale_expected_version_raises_and_does_not_overwrite(repository):
    plan = make_plan()
    repository.create(plan)

    # Someone else already advanced it to version 2.
    repository.update(plan.model_copy(update={"version": 2}), expected_version=1, user_id=USER_A)

    # A second, stale writer still thinks it's version 1 - must be rejected,
    # not silently applied over the newer version.
    with pytest.raises(StaleTripPlanError):
        repository.update(plan.model_copy(update={"version": 2}), expected_version=1, user_id=USER_A)

    loaded = repository.get_active_for_session(USER_A, plan.session_id)
    assert loaded.version == 2  # unchanged by the rejected stale write


def test_update_on_a_never_created_plan_raises_stale_error():
    plan = make_plan()
    repo = InMemoryTripPlanRepository()
    with pytest.raises(StaleTripPlanError):
        repo.update(plan, expected_version=1, user_id=USER_A)


# ---------------------------------------------------------------------------
# Versioning semantics (real-machine question: is a single row that gets
# overwritten in place, with version bumped, the INTENDED design - or should
# every version be a separate, retained row? See this module's own
# docstring and repositories/trip_plan_repository.py's create()/update()
# docstrings for the answer this test locks in: single-row, in-place
# optimistic versioning is intentional. There is no per-version history
# table. The only rows a session ever accumulates are from create()
# superseding a PREVIOUS ACTIVE TRIP (a genuinely new trip replacing an old
# one) - never from update() (a modification to the SAME trip).
# ---------------------------------------------------------------------------

def test_update_never_inserts_a_new_row_it_only_bumps_the_existing_one(repository):
    plan = make_plan()
    repository.create(plan)

    updated = plan.model_copy(update={"version": 2})
    repository.update(updated, expected_version=1, user_id=USER_A)

    # Same id, version bumped, single active row - update() never created a
    # second row/entry for this modification, by design.
    loaded = repository.get_active_for_session(USER_A, plan.session_id)
    assert loaded.id == plan.id
    assert loaded.version == 2

    if isinstance(repository, InMemoryTripPlanRepository):
        assert len(repository._by_id) == 1
    else:
        from db.models import TripPlanRecord
        with repository._session_factory() as session:
            rows = session.query(TripPlanRecord).all()
        assert len(rows) == 1
        assert rows[0].id == plan.id
        assert rows[0].version == 2
        assert rows[0].is_active is True


def test_creating_a_new_trip_supersedes_but_keeps_the_old_row_as_history_only_for_create_not_update(repository):
    # create() superseding a previous ACTIVE trip for the same session DOES
    # leave the old row behind (is_active=False) - this is the ONLY source
    # of multi-row history this repository ever produces, and it only
    # happens for a genuinely NEW trip (create()), never for a modification
    # to an existing one (update() - see the test above).
    first = make_plan()
    repository.create(first)

    second = make_plan(session_id=first.session_id)  # a fresh trip, same session
    repository.create(second)

    if isinstance(repository, InMemoryTripPlanRepository):
        # InMemoryTripPlanRepository emulates "only one active trip per
        # session" by dropping the superseded entry outright (see its own
        # create() docstring) rather than flipping an is_active flag - it
        # has no is_active column to retain history in at all.
        assert len(repository._by_id) == 1
        assert first.id not in repository._by_id
    else:
        from db.models import TripPlanRecord
        with repository._session_factory() as session:
            rows = session.query(TripPlanRecord).all()
        by_id = {r.id: r for r in rows}
        assert len(rows) == 2
        assert by_id[first.id].is_active is False  # superseded, kept as an incidental audit trail
        assert by_id[second.id].is_active is True
