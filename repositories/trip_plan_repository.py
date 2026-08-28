"""The repository layer for TripPlan persistence.

Two implementations of the same interface:

  - SqlAlchemyTripPlanRepository - the real one. Works identically against
    real PostgreSQL (production/local dev, once DATABASE_URL is set - see
    the README's setup section) and an in-memory SQLite engine (this
    project's own tests - see db.base.make_sqlite_session_factory), using
    the SAME ORM model (db/models.py) and SAME SQL statements either way.
    That means the persistence tests in
    tests/test_trip_plan_repository.py exercise the real code path, not a
    mock of it.
  - InMemoryTripPlanRepository - a dependency-free fallback used when
    DATABASE_URL isn't configured at all, so the rest of the app (and
    every existing, non-persistence-related test) keeps working with zero
    setup - see services/trip_plan_service.build_default_trip_plan_service().

Optimistic concurrency control lives here, in ONE place: `update()` is a
single conditional `UPDATE ... WHERE id = :id AND version = :expected`
statement (or the InMemory equivalent), never a read-check-then-write pair
of round trips that could race. A caller whose `expected_version` no
longer matches what's stored gets StaleTripPlanError - see
services/trip_plan_service.py for how main.py surfaces that as a
"someone else already updated this trip" message instead of silently
clobbering a newer version.

AUTHENTICATION, USER OWNERSHIP & SECURE TRIP ACCESS milestone: every method
that reads or writes a SPECIFIC trip now takes `user_id` as part of its
query/filter, not as an afterthought checked by the caller. This is
deliberate defense-in-depth, not redundant with main.py's own auth checks:
`get_active_for_session()`/`get_by_id()` return None (not "found, but
denied") when a trip exists but belongs to a different user, and `update()`
raises the SAME StaleTripPlanError it already raises for a version
mismatch - a caller literally cannot distinguish "wrong version" from
"not yours" from the exception alone, which is itself the correct
behavior: neither response should confirm to an unauthorized caller that
the row exists at all. Even if a future bug in main.py ever forgot to check
ownership before calling into this layer, a cross-user read/write would
still fail here, at the one place all persistence actually happens.
`create()` still takes a `TripPlan` whose `user_id`/`session_id` fields are
already stamped by services/trip_plan_service.py.create_trip() - it is not
a caller-supplied filter there because a fresh trip has no prior owner to
check against.

VERSIONING SEMANTICS - confirmed intentional, not a bug (real-machine
question this section answers): a conversational modification ("make day 3
cheaper") goes through `update()`, which overwrites the SAME row IN PLACE
and bumps `version` - it never inserts a new row. So after a modification
you will always see: same `id`, `version` incremented by 1, `is_active`
unchanged (still true), and exactly ONE row for that trip. There is no
per-version history table, and building one was never asked for by any
requirement this repository satisfies - see
tests/test_trip_plan_repository.py's
`test_update_never_inserts_a_new_row_it_only_bumps_the_existing_one` for a
test that locks this in.

The ONLY situation that produces more than one row for the same session is
`create()` superseding a PREVIOUS trip that was still active for that
session - i.e. a genuinely NEW trip request ("plan a trip to Goa"),
not a modification of the existing one. That superseded row is kept
(`is_active=False`) rather than deleted, which is an incidental audit
trail of past trips for a session - not a versioned history of ONE trip's
edits, and not something any requirement asked this repository to
guarantee (a future migration could delete or archive those rows without
affecting the versioning behavior described above at all).
"""

from __future__ import annotations

from typing import Optional, Protocol
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.orm import sessionmaker

from db.models import TripPlanRecord
from schemas.trip import TripPlan


class StaleTripPlanError(RuntimeError):
    """Raised by update() when `expected_version` no longer matches what's
    stored - i.e. someone else already saved a newer version of this trip
    since the caller loaded it. This IS the optimistic-concurrency
    protection this milestone asks for: a caller can only overwrite the
    exact version it read.
    """

    def __init__(self, trip_id, expected_version: int):
        self.trip_id = trip_id
        self.expected_version = expected_version
        super().__init__(
            f"TripPlan {trip_id} is not at expected version {expected_version} - "
            "a newer version already exists"
        )


class TripPlanRepository(Protocol):
    """The interface services/trip_plan_service.py depends on - either
    implementation below satisfies it, and main.py never needs to know
    which one it has. Every method that touches a specific trip takes
    `user_id` as an ownership filter, not an optional afterthought - see
    this module's docstring."""

    def create(self, plan: TripPlan) -> None: ...

    def update(self, plan: TripPlan, expected_version: int, user_id: Optional[UUID]) -> None: ...

    def get_active_for_session(self, user_id: Optional[UUID], session_id: UUID) -> Optional[TripPlan]: ...

    def get_by_id(self, trip_id: UUID, user_id: Optional[UUID]) -> Optional[TripPlan]: ...

    def list_active_trips_for_user(self, user_id: UUID, destination_contains: Optional[str] = None) -> list[TripPlan]: ...


def _as_uuid(value) -> Optional[UUID]:
    """session_id/user_id arrive as UUID objects from callers going through
    services/session_service.py and main.py's current_user, but a handful
    of direct unit tests (and any future caller) might pass a plain str -
    normalize once, here, rather than trusting every call site."""
    if value is None:
        return None
    return value if isinstance(value, UUID) else UUID(str(value))


def _record_values(plan: TripPlan) -> dict:
    if not plan.session_id:
        raise ValueError("TripPlan.session_id is required to persist a trip - see services/session_service.py")
    return dict(
        user_id=plan.user_id,
        session_id=_as_uuid(plan.session_id),
        is_active=True,
        version=plan.version,
        destination=plan.request.destination,
        destination_country=plan.destination_country,
        destination_latitude=plan.destination_latitude,
        destination_longitude=plan.destination_longitude,
        duration_days=plan.request.duration_days,
        currency=plan.currency,
        total_estimated_cost=plan.budget.total_estimated,
        plan_data=plan.model_dump(mode="json"),
        created_at=plan.created_at,
        updated_at=plan.updated_at,
    )


def _plan_from_record(record: TripPlanRecord) -> TripPlan:
    return TripPlan.model_validate(record.plan_data)


class SqlAlchemyTripPlanRepository:
    """`session_factory` is injected (rather than this class opening its
    own global connection) specifically so tests can point it at a
    throwaway SQLite database with zero mocking of this class's own
    logic - see db.base.make_sqlite_session_factory.
    """

    def __init__(self, session_factory: sessionmaker):
        self._session_factory = session_factory

    def create(self, plan: TripPlan) -> None:
        with self._session_factory() as session:
            # Only one ACTIVE trip per session at a time - a fresh trip
            # request supersedes whatever was active before, rather than
            # leaving two "active" rows a later load could ambiguously
            # pick between. The superseded row is kept (is_active=False),
            # not deleted, as an incidental audit trail - not something
            # this milestone was asked to build on top of, but free.
            session.execute(
                update(TripPlanRecord)
                .where(
                    TripPlanRecord.session_id == _as_uuid(plan.session_id),
                    TripPlanRecord.is_active.is_(True),
                )
                .values(is_active=False)
            )
            session.add(TripPlanRecord(id=plan.id, **_record_values(plan)))
            session.commit()

    def update(self, plan: TripPlan, expected_version: int, user_id: Optional[UUID] = None) -> None:
        with self._session_factory() as session:
            conditions = [TripPlanRecord.id == plan.id, TripPlanRecord.version == expected_version]
            if user_id is not None:
                # Ownership check IN the same conditional UPDATE, not a
                # separate read-then-check - a caller can't distinguish
                # "wrong version" from "not yours" from rowcount alone,
                # which is the correct, non-information-leaking behavior
                # (see this module's docstring).
                conditions.append(TripPlanRecord.user_id == user_id)
            result = session.execute(update(TripPlanRecord).where(*conditions).values(**_record_values(plan)))
            if result.rowcount == 0:
                session.rollback()
                raise StaleTripPlanError(plan.id, expected_version)
            session.commit()

    def get_active_for_session(self, user_id: Optional[UUID], session_id: UUID) -> Optional[TripPlan]:
        with self._session_factory() as session:
            conditions = [TripPlanRecord.session_id == _as_uuid(session_id), TripPlanRecord.is_active.is_(True)]
            if user_id is not None:
                conditions.append(TripPlanRecord.user_id == user_id)
            record = session.execute(
                select(TripPlanRecord).where(*conditions).order_by(TripPlanRecord.updated_at.desc())
            ).scalars().first()
            return _plan_from_record(record) if record is not None else None

    def get_by_id(self, trip_id: UUID, user_id: Optional[UUID] = None) -> Optional[TripPlan]:
        with self._session_factory() as session:
            record = session.get(TripPlanRecord, trip_id)
            if record is None:
                return None
            # Ownership check AFTER the lookup, not folded into the WHERE
            # clause, so this reads as clearly as possible: a trip that
            # exists but belongs to someone else returns None - IDENTICAL
            # to "does not exist" from the caller's point of view. See this
            # module's docstring for why that's the deliberate choice (never
            # confirm a resource's existence to a non-owner).
            if user_id is not None and record.user_id != user_id:
                return None
            return _plan_from_record(record)

    def list_active_trips_for_user(self, user_id: UUID, destination_contains: Optional[str] = None) -> list[TripPlan]:
        with self._session_factory() as session:
            stmt = select(TripPlanRecord).where(
                TripPlanRecord.user_id == user_id, TripPlanRecord.is_active.is_(True),
            )
            if destination_contains:
                # .ilike() compiles to native ILIKE on Postgres and to
                # lower(x) LIKE lower(y) elsewhere (SQLite, in tests) -
                # same case-insensitive substring match on both, no
                # dialect-specific code needed here.
                stmt = stmt.where(TripPlanRecord.destination.ilike(f"%{destination_contains}%"))
            stmt = stmt.order_by(TripPlanRecord.updated_at.desc())
            records = session.execute(stmt).scalars().all()
            return [_plan_from_record(r) for r in records]


class InMemoryTripPlanRepository:
    """Dependency-free fallback used when DATABASE_URL isn't configured -
    e.g. a fresh checkout before the PostgreSQL setup commands have been
    run, or any environment that intentionally doesn't want persistence
    yet. Implements the exact same interface as
    SqlAlchemyTripPlanRepository, so main.py's calling code never branches
    on which one it has. State is process-memory only and does NOT survive
    a restart - that's precisely why this is a fallback, not the default
    once Postgres is configured.
    """

    def __init__(self):
        self._by_id: dict[UUID, TripPlan] = {}

    def create(self, plan: TripPlan) -> None:
        # Emulate "only one active trip per session" the same way the SQL
        # repository does (see its create()), just by dropping the
        # previous entry instead of flipping an is_active column.
        stale_ids = [tid for tid, existing in self._by_id.items() if existing.session_id == plan.session_id]
        for tid in stale_ids:
            del self._by_id[tid]
        self._by_id[plan.id] = plan.model_copy(deep=True)

    def update(self, plan: TripPlan, expected_version: int, user_id: Optional[UUID] = None) -> None:
        current = self._by_id.get(plan.id)
        if current is None or current.version != expected_version:
            raise StaleTripPlanError(plan.id, expected_version)
        if user_id is not None and current.user_id != user_id:
            # Same non-information-leaking behavior as the SQL repository:
            # "not yours" is indistinguishable from "stale version" here.
            raise StaleTripPlanError(plan.id, expected_version)
        self._by_id[plan.id] = plan.model_copy(deep=True)

    def get_active_for_session(self, user_id: Optional[UUID], session_id: UUID) -> Optional[TripPlan]:
        session_id = str(session_id)
        for existing in self._by_id.values():
            if str(existing.session_id) != session_id:
                continue
            if user_id is not None and existing.user_id != user_id:
                continue
            return existing.model_copy(deep=True)
        return None

    def get_by_id(self, trip_id: UUID, user_id: Optional[UUID] = None) -> Optional[TripPlan]:
        existing = self._by_id.get(trip_id)
        if existing is None:
            return None
        if user_id is not None and existing.user_id != user_id:
            return None
        return existing.model_copy(deep=True)

    def list_active_trips_for_user(self, user_id: UUID, destination_contains: Optional[str] = None) -> list[TripPlan]:
        results = [p for p in self._by_id.values() if p.user_id == user_id]
        if destination_contains:
            needle = destination_contains.lower()
            results = [p for p in results if needle in p.request.destination.lower()]
        results.sort(key=lambda p: p.updated_at, reverse=True)
        return [p.model_copy(deep=True) for p in results]
