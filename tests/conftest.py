"""Shared test fixtures.

Sets fake (non-network-reaching) env vars before any app module is imported,
so tests never touch real API keys or real external services. Every test in
this suite is offline: no live LLM calls, no live Geoapify/OpenWeather/
Tavily/ExchangeRate calls.
"""

import os
import uuid

import pytest

os.environ.setdefault("GROQ_API_KEY", "test-groq-key")
os.environ.setdefault("GEMINI_API_KEY", "test-gemini-key")
os.environ.setdefault("GEOAPIFY_API_KEY", "test-geoapify-key")
os.environ.setdefault("OPEN_WEATHER_API_KEY", "test-weather-key")
os.environ.setdefault("EXCHANGE_RATE_API_KEY", "test-exchange-key")
os.environ.setdefault("TAVILY_API_KEY", "test-tavily-key")
# Keep main.py's import-time default-service wiring away from a developer's
# configured PostgreSQL instance. The autouse fixture below replaces those
# defaults with a fresh SQLite-backed application store for every test.
# load_dotenv() in main.py does not overwrite an explicitly-set environment
# variable, including this intentionally empty value.
os.environ["DATABASE_URL"] = ""


# ---------------------------------------------------------------------------
# main._rate_limit_hits is process-global, keyed by client_id (which, for
# every fastapi.testclient.TestClient instance in this whole suite, resolves
# to the same "testclient" host - httpx's test transport doesn't vary it per
# instance). Left alone, that means hits accumulate ACROSS every test file
# that calls /query in a single pytest run, inside the real 60-second sliding
# window main._is_rate_limited() uses - a test can get spuriously 429'd not
# because of anything it did, but because of how many /query calls other,
# unrelated test files happened to make moments earlier in the same process.
#
# A handful of test files that fire many /query calls within one test
# already work around this locally (see their own `bypass_rate_limiting`
# fixtures, which replace main._is_rate_limited entirely). This autouse
# fixture instead just resets the shared hit-counter dict before every test,
# so each test starts with a clean rate-limit window - the real rate
# limiting logic still runs and is still exercised (see
# tests/test_health.py::test_rate_limit_returns_429_after_threshold, which
# sets its own tight threshold and hit-count within the test body), it just
# no longer leaks state between unrelated tests/files.
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _isolated_application_state(monkeypatch):
    """Give every application test one shared, throwaway SQLite store.

    Auth users/sessions, conversation sessions/messages, and trip plans must
    share a factory because their ORM records are related by foreign keys.
    Patching the application instances here keeps this strictly test-only;
    production still builds its services from DATABASE_URL as before.
    """
    import main
    from db import base
    from db.base import make_sqlite_session_factory
    from repositories.auth_session_repository import SqlAlchemyAuthSessionRepository
    from repositories.conversation_message_repository import (
        SqlAlchemyConversationMessageRepository,
    )
    from repositories.conversation_session_repository import (
        SqlAlchemyConversationSessionRepository,
    )
    from repositories.trip_plan_repository import SqlAlchemyTripPlanRepository
    from repositories.user_repository import SqlAlchemyUserRepository
    from services.auth_service import AuthService
    from services.conversation_message_service import ConversationMessageService
    from services.session_service import ConversationSessionService
    from services.trip_plan_service import TripPlanService

    session_factory = make_sqlite_session_factory()

    monkeypatch.setattr(
        main,
        "auth_service",
        AuthService(
            SqlAlchemyUserRepository(session_factory),
            SqlAlchemyAuthSessionRepository(session_factory),
            main.auth_service._session_ttl,
        ),
    )
    monkeypatch.setattr(
        main,
        "conversation_session_service",
        ConversationSessionService(
            SqlAlchemyConversationSessionRepository(session_factory),
        ),
    )
    monkeypatch.setattr(
        main,
        "conversation_message_service",
        ConversationMessageService(
            SqlAlchemyConversationMessageRepository(session_factory),
        ),
    )
    monkeypatch.setattr(
        main,
        "trip_plan_service",
        TripPlanService(SqlAlchemyTripPlanRepository(session_factory)),
    )
    # A small number of tests perform an operator-style SQL update through
    # db.base.get_session_factory(); route that access to this same database.
    monkeypatch.setattr(base, "get_session_factory", lambda: session_factory)

    main._rate_limit_hits.clear()
    yield
    main._rate_limit_hits.clear()


# ---------------------------------------------------------------------------
# AUTHENTICATION, USER OWNERSHIP & SECURE TRIP ACCESS milestone: /query (and
# every route except /health, /ready, and /auth/*) now requires an
# authenticated session - see main.py's get_current_user dependency. This
# helper is the one place every test file that exercises /query goes
# through to get an authenticated TestClient, so the auth flow itself
# (register -> cookie set -> reused on every subsequent request by
# httpx's built-in cookie jar) is exercised for real, not mocked.
# ---------------------------------------------------------------------------

DEFAULT_TEST_PASSWORD = "TestPassword123!"


def unique_email(label: str = "user") -> str:
    """A fresh, never-before-used email for a test that needs one - most
    callers don't need to control the address at all (see
    register_and_login below), but a few ownership tests need two DISTINCT,
    known-different users."""
    return f"{label}-{uuid.uuid4().hex}@example.com"


def register_and_login(app, email: str | None = None, password: str = DEFAULT_TEST_PASSWORD):
    """Registers a brand-new account against the real /auth/register
    endpoint (which also establishes the HttpOnly auth cookie - see
    main.py's own docstring on why registration auto-authenticates for
    this minimal auth system) and returns (client, user_public_dict).

    The returned TestClient is already authenticated for every subsequent
    request it makes: FastAPI's TestClient is built on httpx.Client, whose
    cookie jar persists across calls made with the SAME client instance -
    exactly how a real browser tab would behave across multiple fetch()
    calls to the same origin. A caller never needs to touch the cookie
    directly.
    """
    from fastapi.testclient import TestClient

    client = TestClient(app)
    email = email or unique_email()
    resp = client.post("/auth/register", json={"email": email, "password": password})
    assert resp.status_code == 201, f"registration failed: {resp.status_code} {resp.text}"
    return client, resp.json()


def user_uuid(user: dict) -> uuid.UUID:
    """user["id"] comes back from the API as a JSON string - most direct
    service/repository-level assertions need the real uuid.UUID object."""
    return uuid.UUID(user["id"])


def internal_session_id(user: dict, label: str) -> str:
    """Translates a human-readable test label (e.g. "session-modify") into
    the REAL internal session id main.py's /query route actually persists
    trips under - the exact same resolution
    services/session_service.ConversationSessionService applies to that
    label for that user inside the real request (see that module's
    docstring for the deterministic-per-user derivation). Tests that assert
    against TripPlanService/repository state directly (bypassing the HTTP
    layer) need this to look up the SAME session a prior HTTP call under
    that label actually used - calling resolve() again for the same
    (user, label) pair is idempotent, it does not create a second session.
    """
    import main

    return main.conversation_session_service.resolve(user_uuid(user), label)
