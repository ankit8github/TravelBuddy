"""Service layer for persistent conversation history."""

from __future__ import annotations

import uuid

from repositories.conversation_message_repository import (
    ConversationMessage,
    ConversationMessageRepository,
)


class ConversationMessageService:
    def __init__(
        self,
        repository: ConversationMessageRepository,
    ):
        self._repository = repository

    def record_turn(
        self,
        session_id: str | uuid.UUID,
        question: str,
        answer: str,
    ) -> None:
        real_session_id = uuid.UUID(str(session_id))

        self._repository.create(
            real_session_id,
            "user",
            question,
        )

        self._repository.create(
            real_session_id,
            "assistant",
            answer,
        )

    def list_for_session(
        self,
        session_id: str | uuid.UUID,
    ) -> list[ConversationMessage]:
        return self._repository.list_for_session(
            uuid.UUID(str(session_id))
        )


def build_default_conversation_message_service(
) -> ConversationMessageService:
    from db.base import get_ready_session_factory

    from repositories.conversation_message_repository import (
        InMemoryConversationMessageRepository,
        SqlAlchemyConversationMessageRepository,
    )

    session_factory = get_ready_session_factory()

    if session_factory is None:
        return ConversationMessageService(
            InMemoryConversationMessageRepository()
        )

    return ConversationMessageService(
        SqlAlchemyConversationMessageRepository(
            session_factory
        )
    )