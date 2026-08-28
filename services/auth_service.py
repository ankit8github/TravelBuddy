"""Business logic for registration, login, logout, and "who is making this
request" - the AUTHENTICATION half of the AUTHENTICATION, USER OWNERSHIP &
SECURE TRIP ACCESS milestone (services/session_service.py is the separate
OWNERSHIP-of-conversations half).

main.py talks to ONE AuthService instance (see build_default_auth_service()
below), exactly like it talks to one TripPlanService - it never touches
UserRepository/AuthSessionRepository or the database directly, and never
needs to know whether persistence is backed by real PostgreSQL or the
in-memory fallback.

Design choice worth calling out explicitly (also documented in the
README): registering an account here ALSO immediately establishes an
authenticated session (see main.py's POST /auth/register, which calls
register() then create_auth_session() and sets the cookie in the same
request) - a minimal, interview-appropriate simplification. A production
system with email verification would NOT do this (it would require a
separate, explicit login after verifying the address); this project has no
email delivery at all, so there is nothing to verify, and requiring a
redundant login call immediately after registration would add friction
without adding any real security.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Optional

from auth.security import generate_auth_token, hash_auth_token, hash_password, verify_password
from repositories.auth_session_repository import AuthSessionRepository
from repositories.user_repository import EmailAlreadyRegisteredError, User, UserRepository

__all__ = [
    "AuthService",
    "EmailAlreadyRegisteredError",
    "InvalidCredentialsError",
    "build_default_auth_service",
]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class InvalidCredentialsError(Exception):
    """Raised by authenticate() for EITHER "no such email" or "wrong
    password" - deliberately the SAME exception for both, so main.py's
    POST /auth/login can never accidentally leak "that email doesn't exist"
    vs. "that password is wrong" (a classic account-enumeration leak) to an
    unauthenticated caller.
    """


class AuthService:
    def __init__(self, user_repo: UserRepository, auth_session_repo: AuthSessionRepository, session_ttl: timedelta):
        self._users = user_repo
        self._auth_sessions = auth_session_repo
        self._session_ttl = session_ttl

    @staticmethod
    def _normalize_email(email: str) -> str:
        # Case-insensitive email matching (the common, expected UX -
        # "Alice@example.com" and "alice@example.com" are the same
        # account) without needing a citext column - normalize once, here,
        # before every lookup AND before every insert.
        return email.strip().lower()

    def register(self, email: str, password: str) -> User:
        """Create a new account with role="user" (the fixed default - see
        db.models.UserRecord.role; there is no way to self-register as
        admin through this API). Raises EmailAlreadyRegisteredError if the
        (normalized) email is already taken - see
        repositories/user_repository.py's docstring for why that check is
        ultimately enforced by the database's own unique index, not just a
        Python-level check-then-insert.
        """
        normalized = self._normalize_email(email)
        password_hash = hash_password(password)
        return self._users.create(email=normalized, password_hash=password_hash, role="user")

    def authenticate(self, email: str, password: str) -> User:
        """Verify credentials and return the matching User, or raise
        InvalidCredentialsError - never returns None (a caller forgetting
        to check for None is a real, common bug class; an exception can't
        be silently ignored the same way).
        """
        user = self._users.get_by_email(self._normalize_email(email))
        if user is None or not verify_password(password, user.password_hash):
            raise InvalidCredentialsError()
        return user

    def create_auth_session(self, user_id: uuid.UUID) -> str:
        """Mint a new authentication session for `user_id` and return the
        RAW token - this is the ONLY point in the entire system where the
        plaintext token exists; the caller (main.py) must put it straight
        into the HttpOnly cookie and never log, store, or return it any
        other way. Only its hash is persisted (see
        repositories/auth_session_repository.py).
        """
        token = generate_auth_token()
        expires_at = _utcnow() + self._session_ttl
        self._auth_sessions.create(user_id=user_id, token_hash=hash_auth_token(token), expires_at=expires_at)
        return token

    def get_user_for_token(self, token: Optional[str]) -> Optional[User]:
        """The authenticated User for a raw cookie token, or None if the
        token is missing, unknown, expired, or has been revoked (logged
        out) - main.py's get_current_user dependency turns None into HTTP
        401. This is the ONLY function in the codebase that establishes
        "who is making this request" - the LLM/agent layer never sees, and
        never decides, this (see the README's "architectural constraint"
        section).
        """
        if not token:
            return None
        auth_session = self._auth_sessions.get_active_by_token_hash(hash_auth_token(token))
        if auth_session is None:
            return None
        return self._users.get_by_id(auth_session.user_id)

    def logout(self, token: Optional[str]) -> None:
        """Revoke the auth session behind `token`, if any - a REAL
        server-side invalidation (see db.models.AuthSessionRecord's
        docstring), not just "the browser forgets the cookie". Safe to call
        with an already-invalid/missing token (a no-op), so main.py's
        POST /auth/logout never needs to check first.
        """
        if token:
            self._auth_sessions.revoke_by_token_hash(hash_auth_token(token))


def build_default_auth_service() -> AuthService:
    """The AuthService main.py actually uses at startup - real PostgreSQL
    when DATABASE_URL is configured and reachable, the in-memory fallback
    otherwise. Mirrors services/trip_plan_service.build_default_trip_plan_service()
    exactly (same db.base.get_ready_session_factory() check, same
    never-raises guarantee) so authentication's own unavailability can
    never prevent the app from starting, exactly like trip persistence's
    unavailability doesn't.
    """
    import os

    from db.base import get_ready_session_factory
    from repositories.auth_session_repository import InMemoryAuthSessionRepository, SqlAlchemyAuthSessionRepository
    from repositories.user_repository import InMemoryUserRepository, SqlAlchemyUserRepository

    session_ttl = timedelta(hours=int(os.getenv("AUTH_SESSION_TTL_HOURS", "168")))  # 7 days default

    session_factory = get_ready_session_factory()
    if session_factory is None:
        return AuthService(InMemoryUserRepository(), InMemoryAuthSessionRepository(), session_ttl)
    return AuthService(
        SqlAlchemyUserRepository(session_factory), SqlAlchemyAuthSessionRepository(session_factory), session_ttl,
    )
