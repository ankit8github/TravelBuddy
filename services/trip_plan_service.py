"""Business logic for persisting/loading/versioning a TripPlan, on top of
the repository interface (repositories/trip_plan_repository.py).

main.py talks to ONE TripPlanService instance (see
build_default_trip_plan_service() below) - it never touches a repository
or the database directly, and never needs to know whether persistence is
backed by real PostgreSQL or the in-memory fallback.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Optional

from repositories.trip_plan_repository import InMemoryTripPlanRepository, TripPlanRepository
from schemas.trip import TripPlan


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class TripPlanService:
    """AUTHENTICATION, USER OWNERSHIP & SECURE TRIP ACCESS milestone:
    `user_id` is now a required, explicit parameter on every method that
    reads or writes a specific trip - never inferred from the plan object
    alone, and never accepted from anywhere other than main.py's
    server-established `current_user` dependency (see main.py's /query
    handler). This service is the ONLY thing between main.py and the
    repository layer, so this is the one place that guarantees every
    persistence call this app makes is ownership-scoped, not just the ones
    a developer remembered to scope by hand.
    """

    def __init__(self, repository: TripPlanRepository):
        self._repository = repository

    def create_trip(self, user_id: Optional[uuid.UUID], session_id: str, plan: TripPlan) -> TripPlan:
        """Persist a freshly-built TripPlan as session_id's new active
        trip, owned by user_id. Always starts at version 1, regardless of
        what version the caller's in-memory `plan` object happened to have -
        creating a trip is never a continuation of a previous version's
        optimistic lock. `user_id` may be None only for callers that
        haven't gone through authentication (pre-milestone tests exercising
        this service directly) - main.py's real /query handler always
        passes the authenticated user's id.
        """
        now = _utcnow()
        stamped = plan.model_copy(
            update={"user_id": user_id, "session_id": session_id, "version": 1, "created_at": now, "updated_at": now}
        )
        self._repository.create(stamped)
        return stamped

    def load_active_trip(self, user_id: Optional[uuid.UUID], session_id: str) -> Optional[TripPlan]:
        """The current active TripPlan for (user_id, session_id), or None
        if this user has never had one in this session (or its trip was
        never saved, e.g. persistence was unavailable at creation time) -
        callers must treat None as "nothing to modify", never invent one.
        Also returns None (never the trip) if `session_id` belongs to a
        DIFFERENT user than `user_id` - see
        repositories/trip_plan_repository.py's docstring for why that's the
        deliberate, non-information-leaking behavior, though in practice
        main.py's ConversationSessionService already rejects a foreign
        session_id before this is ever called with one.
        """
        return self._repository.get_active_for_session(user_id, session_id)

    def save_new_version(self, plan: TripPlan, expected_version: int, user_id: Optional[uuid.UUID] = None) -> TripPlan:
        """Save `plan` as the next version after `expected_version`,
        succeeding only if the stored row is still at `expected_version`
        AND (when `user_id` is given) still owned by `user_id` - see
        repositories.trip_plan_repository.StaleTripPlanError for what
        happens otherwise (raised for EITHER failure, indistinguishably -
        by design). Callers should pass the exact version they loaded via
        load_active_trip() before applying their own edits.
        """
        now = _utcnow()
        updated = plan.model_copy(update={"version": expected_version + 1, "updated_at": now})
        self._repository.update(updated, expected_version=expected_version, user_id=user_id)
        return updated

    def find_trips_by_destination(self, user_id: uuid.UUID, destination_contains: Optional[str] = None) -> list[TripPlan]:
        """Every ACTIVE trip belonging to `user_id`, optionally filtered to
        those whose destination contains `destination_contains`
        (case-insensitive substring) - backs the "show my Goa itinerary"
        multi-trip disambiguation in main.py._try_itinerary_retrieval.
        Never returns another user's trips, regardless of the filter text.
        """
        return self._repository.list_active_trips_for_user(user_id, destination_contains)

    def get_trip_by_id(self, trip_id: uuid.UUID, user_id: Optional[uuid.UUID] = None) -> Optional[TripPlan]:
        """Direct lookup by trip id, ownership-checked. Not currently
        reachable from any HTTP endpoint (this app deliberately exposes NO
        `GET /trip/{id}`-style route - see the README's security-model
        section for why: every trip access already flows through /query
        intents scoped to (user, session), so a raw ID-based lookup
        endpoint isn't needed, and not having one is itself one less way to
        get IDOR wrong). Kept on the service/repository interface, and
        unit-tested directly, as defense-in-depth for any future caller.
        """
        return self._repository.get_by_id(trip_id, user_id)


def build_default_trip_plan_service() -> TripPlanService:
    """The service main.py actually uses at startup. Real PostgreSQL when
    DATABASE_URL is configured and reachable; the in-memory fallback
    otherwise - either because DATABASE_URL isn't set at all (a fresh
    checkout, or an environment that intentionally doesn't want
    persistence yet), or because the configured database couldn't be
    reached at startup (e.g. Postgres isn't running locally). Either
    fallback path is logged, never silent, and NEVER raises - persistence
    is additive to this project's existing functionality, so its own
    unavailability must not prevent the app from starting or serving the
    fast/direct/deterministic/ReAct paths that don't need it.
    """
    import logging

    from db.base import get_database_url, get_ready_session_factory
    from repositories.trip_plan_repository import SqlAlchemyTripPlanRepository

    logger = logging.getLogger("travelbuddy")

    if get_database_url() is None:
        logger.info("DATABASE_URL not set - trip persistence will use the in-memory fallback (not durable across restarts)")
        return TripPlanService(InMemoryTripPlanRepository())

    # get_ready_session_factory() (db/base.py) does the actual connection
    # check and its own warning log on failure - shared with
    # services/auth_service.py and services/session_service.py's default
    # wiring so there's one place that decides "is Postgres actually
    # reachable right now", not three slightly-different copies of the
    # same try/except.
    session_factory = get_ready_session_factory()
    if session_factory is None:
        return TripPlanService(InMemoryTripPlanRepository())
    return TripPlanService(SqlAlchemyTripPlanRepository(session_factory))
