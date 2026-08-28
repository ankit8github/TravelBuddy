"""Repository layer for conversation sessions.

A conversation session belongs to exactly one authenticated user.
This repository intentionally contains storage operations only; ownership
policy is enforced by the service layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional, Protocol
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.orm import sessionmaker

from db.models import ConversationSessionRecord


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class ConversationSession:
    id: UUID
    user_id: UUID
    created_at: datetime
    last_active_at: datetime


def _from_record(record: ConversationSessionRecord) -> ConversationSession:
    return ConversationSession(
        id=record.id,
        user_id=record.user_id,
        created_at=record.created_at,
        last_active_at=record.last_active_at,
    )

class ConversationSessionRepository(Protocol):
    def create(self, session_id: UUID, user_id: UUID) -> ConversationSession: ...

    def get_by_id(self, session_id: UUID) -> Optional[ConversationSession]: ...

    def list_for_user(self, user_id: UUID) -> list[ConversationSession]: ...

    def touch(self, session_id: UUID) -> None: ...

class SqlAlchemyConversationSessionRepository:
    def __init__(self, session_factory: sessionmaker):
        self._session_factory = session_factory

    def create(
        self,
        session_id: UUID,
        user_id: UUID,
    ) -> ConversationSession:
        now = _utcnow()

        record = ConversationSessionRecord(
            id=session_id,
            user_id=user_id,
            created_at=now,
            last_active_at=now,
        )

        with self._session_factory() as session:
            session.add(record)
            session.commit()
            session.refresh(record)
            return _from_record(record)

    def get_by_id(
        self,
        session_id: UUID,
    ) -> Optional[ConversationSession]:
        with self._session_factory() as session:
            record = session.get(
                ConversationSessionRecord,
                session_id,
            )

            return (
                _from_record(record)
                if record is not None
                else None
            )

    def list_for_user(
        self,
        user_id: UUID,
    ) -> list[ConversationSession]:
        with self._session_factory() as session:
            records = session.scalars(
                select(ConversationSessionRecord)
                .where(
                    ConversationSessionRecord.user_id == user_id
                )
                .order_by(
                    ConversationSessionRecord.last_active_at.desc()
                )
            ).all()

            return [
                _from_record(record)
                for record in records
            ]

    def touch(self, session_id: UUID) -> None:
        with self._session_factory() as session:
            session.execute(
                update(ConversationSessionRecord)
                .where(
                    ConversationSessionRecord.id == session_id
                )
                .values(last_active_at=_utcnow())
            )

            session.commit()


class InMemoryConversationSessionRepository:
    def __init__(self):
        self._by_id: dict[UUID, ConversationSession] = {}

    def create(
        self,
        session_id: UUID,
        user_id: UUID,
    ) -> ConversationSession:
        now = _utcnow()

        obj = ConversationSession(
            id=session_id,
            user_id=user_id,
            created_at=now,
            last_active_at=now,
        )

        self._by_id[session_id] = obj

        return obj

    def get_by_id(
        self,
        session_id: UUID,
    ) -> Optional[ConversationSession]:
        return self._by_id.get(session_id)

    def list_for_user(
        self,
        user_id: UUID,
    ) -> list[ConversationSession]:
        sessions = [
            session
            for session in self._by_id.values()
            if session.user_id == user_id
        ]

        return sorted(
            sessions,
            key=lambda session: session.last_active_at,
            reverse=True,
        )

    def touch(self, session_id: UUID) -> None:
        obj = self._by_id.get(session_id)

        if obj is not None:
            obj.last_active_at = _utcnow()