"""SQLAlchemy engine/session plumbing for TripPlan persistence.

Deliberately lazy and optional: importing this module (and therefore
importing main.py) must NEVER require a reachable Postgres server -
exactly like this project's existing "an optional dependency's absence
degrades, never crashes" rule (LLM provider fallback in
utils/llm_fallback.py, Tavily fallback in Agent/deterministic_planner.py,
etc.). DATABASE_URL unset (the default in a fresh checkout, before a
developer has run this milestone's PostgreSQL setup commands) simply means
get_engine() is never called - see services/trip_plan_service.py's
build_default_trip_plan_service(), which falls back to an in-memory
repository instead.
"""

from __future__ import annotations

import os
from typing import Optional

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from sqlalchemy.pool import StaticPool


class Base(DeclarativeBase):
    """Shared declarative base for every ORM model in db/models.py, and
    the target of Base.metadata.create_all() in make_sqlite_session_factory
    (tests) / the source of truth Alembic's migrations/env.py autogenerates
    against."""


_engine = None
_session_factory: Optional[sessionmaker] = None


def get_database_url() -> Optional[str]:
    """DATABASE_URL, e.g.
    postgresql+psycopg2://travelbuddy:travelbuddy@localhost:5432/travelbuddy
    - see .env.example. Returns None (not a default), so callers can
    distinguish "not configured" from "configured but empty", which is
    what decides real-Postgres vs in-memory-fallback in
    services/trip_plan_service.py.
    """
    value = os.getenv("DATABASE_URL", "").strip()
    return value or None


def get_engine():
    """Lazily creates (and caches) the SQLAlchemy engine. Only ever called
    once DATABASE_URL is confirmed set - see build_default_trip_plan_service().
    pool_pre_ping=True so a Postgres restart/idle-connection-drop during
    local development surfaces as a fresh reconnect, not a stale-connection
    error on the next request.
    """
    global _engine
    if _engine is None:
        url = get_database_url()
        if url is None:
            raise RuntimeError(
                "DATABASE_URL is not set - see .env.example / the README's PostgreSQL setup section"
            )
        _engine = create_engine(url, pool_pre_ping=True, future=True)
    return _engine


def get_session_factory() -> sessionmaker:
    global _session_factory
    if _session_factory is None:
        _session_factory = sessionmaker(bind=get_engine(), expire_on_commit=False, future=True)
    return _session_factory


def get_ready_session_factory():
    """Returns a working sessionmaker if DATABASE_URL is set AND a
    connection can actually be established right now, or None otherwise -
    NEVER raises. Shared by every service that needs "real Postgres if
    reachable, else degrade" startup behavior (services/trip_plan_service.py,
    services/auth_service.py, services/session_service.py's default wiring
    in main.py) so there's exactly ONE place that decides "is the database
    actually usable", rather than each service re-implementing its own
    try/except connectivity probe with slightly different log wording.
    """
    import logging

    from utils.redaction import redact_secrets

    logger = logging.getLogger("travelbuddy")

    url = get_database_url()
    if url is None:
        return None
    try:
        factory = get_session_factory()
        # Fail fast at startup, not on the first real request.
        with factory() as session:
            session.connection()
        return factory
    except Exception as e:
        logger.warning(
            "DATABASE_URL is set but PostgreSQL is not reachable, falling back to in-memory storage "
            "(not durable across restarts): %s",
            redact_secrets(str(e)),
        )
        return None


def make_sqlite_session_factory(url: str = "sqlite:///:memory:") -> sessionmaker:
    """Test/offline helper: a SQLite-backed engine using the exact same ORM
    models (db/models.py) and repository code
    (repositories/trip_plan_repository.SqlAlchemyTripPlanRepository) that
    run against real Postgres in production - see that module's docstring
    for why this makes the persistence tests real integration tests
    against real SQL, not mocks of this project's own repository code.
    """
    # Import at call time, not module import time, to avoid a circular
    # import (db.models imports db.base.Base).
    from db import models  # noqa: F401  (registers TripPlanRecord on Base.metadata)

    engine = create_engine(
        url,
        future=True,
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )

    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False, future=True)
