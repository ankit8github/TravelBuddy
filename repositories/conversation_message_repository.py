"""Repository for user-visible conversation history.

ConversationSessionRecord identifies the conversation.
ConversationMessageRecord stores only the messages that should be displayed
by the frontend when a conversation is reopened.

Internal LangGraph tool messages are deliberately not stored here.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from db.models import ConversationMessageRecord


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class ConversationMessage:
    id: UUID
    session_id: UUID
    role: str
    content: str
    created_at: datetime


class ConversationMessageRepository(Protocol):
    def create(
        self,
        session_id: UUID,
        role: str,
        content: str,
    ) -> ConversationMessage: ...

    def list_for_session(
        self,
        session_id: UUID,
    ) -> list[ConversationMessage]: ...


class SqlAlchemyConversationMessageRepository:
    def __init__(self, session_factory: sessionmaker):
        self._session_factory = session_factory

    def create(
        self,
        session_id: UUID,
        role: str,
        content: str,
    ) -> ConversationMessage:
        record = ConversationMessageRecord(
            id=uuid4(),
            session_id=session_id,
            role=role,
            content=content,
            created_at=_utcnow(),
        )

        with self._session_factory() as session:
            session.add(record)
            session.commit()
            session.refresh(record)

            return _from_record(record)

    def list_for_session(
        self,
        session_id: UUID,
    ) -> list[ConversationMessage]:
        with self._session_factory() as session:
            records = session.scalars(
                select(ConversationMessageRecord)
                .where(
                    ConversationMessageRecord.session_id == session_id
                )
                .order_by(
                    ConversationMessageRecord.created_at.asc(),
                    ConversationMessageRecord.id.asc(),
                )
            ).all()

            return [
                _from_record(record)
                for record in records
            ]


class InMemoryConversationMessageRepository:
    """Fallback repository used when PostgreSQL is unavailable."""

    def __init__(self):
        self._messages: list[ConversationMessage] = []

    def create(
        self,
        session_id: UUID,
        role: str,
        content: str,
    ) -> ConversationMessage:
        message = ConversationMessage(
            id=uuid4(),
            session_id=session_id,
            role=role,
            content=content,
            created_at=_utcnow(),
        )

        self._messages.append(message)

        return message

    def list_for_session(
        self,
        session_id: UUID,
    ) -> list[ConversationMessage]:
        return [
            message
            for message in self._messages
            if message.session_id == session_id
        ]


def _from_record(
    record: ConversationMessageRecord,
) -> ConversationMessage:
    return ConversationMessage(
        id=record.id,
        session_id=record.session_id,
        role=record.role,
        content=record.content,
        created_at=record.created_at,
    )