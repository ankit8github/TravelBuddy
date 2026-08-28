"""The repository layer for user accounts (AUTHENTICATION, USER OWNERSHIP &
SECURE TRIP ACCESS milestone).

Same two-implementation shape as repositories/trip_plan_repository.py, for
the same reason: SqlAlchemyUserRepository against real Postgres (or a
throwaway SQLite database in tests - db.base.make_sqlite_session_factory)
and InMemoryUserRepository as the dependency-free fallback when
DATABASE_URL isn't configured, satisfying the exact same interface so
services/auth_service.py never branches on which one it has.

Email uniqueness is enforced at TWO layers, deliberately: the database
(db.models.UserRecord's unique index on `email`) is the actual guarantee -
a race between two concurrent registrations for the same email can only be
correctly resolved by the database's own constraint, not by a
check-then-insert in Python (which has a TOCTOU gap). This repository's
create() catches the resulting IntegrityError and translates it into
EmailAlreadyRegisteredError so callers never need to know it was a raw SQL
constraint violation. InMemoryUserRepository re-implements the same
check-then-insert race window intentionally (it's a single-process,
non-concurrent-safe fallback exactly like InMemoryTripPlanRepository
already is) - good enough for local dev without Postgres, not a promise of
safety under real concurrency.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional, Protocol
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from db.models import UserRecord


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class EmailAlreadyRegisteredError(Exception):
    """Raised by create() when the email is already taken - main.py turns
    this into HTTP 409, never a raw 500."""

    def __init__(self, email: str):
        self.email = email
        super().__init__(f"Email {email!r} is already registered")


@dataclass
class User:
    """Plain domain object - deliberately NOT the ORM row itself (a caller
    holding this after the SQLAlchemy session that loaded it has closed
    must never trigger a lazy-load), and NOT schemas.auth.UserPublic either
    (that's the API-facing shape; this one still carries password_hash,
    which UserPublic structurally excludes).
    """

    id: UUID
    email: str
    password_hash: str
    role: str
    created_at: datetime
    updated_at: datetime


def _user_from_record(record: UserRecord) -> User:
    return User(
        id=record.id, email=record.email, password_hash=record.password_hash,
        role=record.role, created_at=record.created_at, updated_at=record.updated_at,
    )


class UserRepository(Protocol):
    def create(self, email: str, password_hash: str, role: str = "user") -> User: ...

    def get_by_email(self, email: str) -> Optional[User]: ...

    def get_by_id(self, user_id: UUID) -> Optional[User]: ...

    def list_all(self) -> list[User]: ...


class SqlAlchemyUserRepository:
    def __init__(self, session_factory: sessionmaker):
        self._session_factory = session_factory

    def create(self, email: str, password_hash: str, role: str = "user") -> User:
        now = _utcnow()
        record = UserRecord(
            id=uuid4(), email=email, password_hash=password_hash, role=role, created_at=now, updated_at=now,
        )
        with self._session_factory() as session:
            session.add(record)
            try:
                session.commit()
            except IntegrityError:
                session.rollback()
                raise EmailAlreadyRegisteredError(email)
            session.refresh(record)
            return _user_from_record(record)

    def get_by_email(self, email: str) -> Optional[User]:
        with self._session_factory() as session:
            record = session.execute(select(UserRecord).where(UserRecord.email == email)).scalars().first()
            return _user_from_record(record) if record is not None else None

    def get_by_id(self, user_id: UUID) -> Optional[User]:
        with self._session_factory() as session:
            record = session.get(UserRecord, user_id)
            return _user_from_record(record) if record is not None else None

    def list_all(self) -> list[User]:
        with self._session_factory() as session:
            records = session.execute(select(UserRecord).order_by(UserRecord.created_at)).scalars().all()
            return [_user_from_record(r) for r in records]


class InMemoryUserRepository:
    """Dependency-free fallback used when DATABASE_URL isn't configured -
    same role as InMemoryTripPlanRepository. State is process-memory only
    and does NOT survive a restart.
    """

    def __init__(self):
        self._by_id: dict[UUID, User] = {}
        self._by_email: dict[str, UUID] = {}

    def create(self, email: str, password_hash: str, role: str = "user") -> User:
        if email in self._by_email:
            raise EmailAlreadyRegisteredError(email)
        now = _utcnow()
        user = User(id=uuid4(), email=email, password_hash=password_hash, role=role, created_at=now, updated_at=now)
        self._by_id[user.id] = user
        self._by_email[email] = user.id
        return user

    def get_by_email(self, email: str) -> Optional[User]:
        user_id = self._by_email.get(email)
        return self._by_id.get(user_id) if user_id is not None else None

    def get_by_id(self, user_id: UUID) -> Optional[User]:
        return self._by_id.get(user_id)

    def list_all(self) -> list[User]:
        return sorted(self._by_id.values(), key=lambda u: u.created_at)
