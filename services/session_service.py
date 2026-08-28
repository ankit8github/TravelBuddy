"""Conversation-session resolution and ownership - the OWNERSHIP half of the
AUTHENTICATION, USER OWNERSHIP & SECURE TRIP ACCESS milestone
(services/auth_service.py is the separate AUTHENTICATION half).

A `session_id` in QueryRequest (main.py) is a CONVERSATION identifier, not
a security token - but which conversation it refers to must still never be
decided by trusting the client outright: this module is what turns "a
session_id string the client sent" into "a session_id this specific
authenticated user is actually allowed to use", every single time, for
every /query request.

Resolution rules (see resolve() below for the implementation):

  1. No session_id given -> mint a brand new one, owned by this user
     (matches existing "no session_id yet" behavior, just now with a real
     owner).
  2. session_id given, and it parses as a real UUID -> this IS the
     security-relevant path, because the ONLY way a client could ever be
     holding a real UUID is because the server issued it to SOME user at
     registration/first-message time. Look it up:
       - doesn't exist yet -> a client is allowed to pre-generate its own
         conversation id (see main.py's frontend-facing docs / the
         milestone's "acceptable to persist a non-sensitive conversation
         identifier client-side" note) - create it, owned by this user.
       - exists and belongs to THIS user -> touch last_active_at, use it.
       - exists and belongs to a DIFFERENT user -> ForeignSessionError.
         This is the actual IDOR protection: "user B cannot use user A's
         session_id" (a real session_id can only be "known" by having been
         issued to A - there's no other way to guess a 122-bit random
         value).
  3. session_id given, but is NOT a valid UUID (e.g. this project's own
     test suite's human-readable labels like "session-modify", predating
     this milestone) -> deterministically derive a stable internal UUID
     from (user_id, that exact string) via uuid5. The SAME label always
     maps to the SAME session FOR THE SAME USER (so a test/label-based
     caller's multi-turn conversation keeps working unchanged - see
     tests/test_query_routing_trip_modification.py for extensive use of
     this), while two DIFFERENT users using the identical label can never
     collide into the same session (namespacing on user_id is what
     guarantees that). This is NOT a security mechanism (a non-UUID label
     was never a real, previously-issued identifier a real client could
     have "known" belonged to someone else - the server never issues
     non-UUID ids), it exists purely for backward-compatible, human-
     readable conversation labels to keep working per-user.

Either way, resolve() ALWAYS returns the real internal UUID (as a string) -
main.py decides separately whether to echo the client's original label
back in the API response, for callers that expect to get back exactly what
they sent (see main.py's own comment on this at the /query handler).
"""

from __future__ import annotations

import uuid
from typing import Optional

from repositories.conversation_session_repository import ConversationSessionRepository

__all__ = ["ConversationSessionService", "ForeignSessionError", "build_default_conversation_session_service"]

# Fixed, arbitrary namespace UUID for the uuid5 derivation described above -
# it only needs to be STABLE (never change between restarts/deployments),
# not secret or random.
_LABEL_NAMESPACE = uuid.UUID("3fae5a9e-9c1a-4b8e-8f8a-6a6b4a2f7d31")


class ForeignSessionError(Exception):
    """Raised by resolve() when the client-supplied session_id is a real,
    previously-issued session id that belongs to a DIFFERENT user. main.py
    turns this into HTTP 403 - see main.py's docstring on why 403 (not 404)
    is the right response for this specific case.
    """

    def __init__(self, session_id: uuid.UUID):
        self.session_id = session_id
        super().__init__(f"session_id {session_id} does not belong to the authenticated user")


class ConversationSessionService:
    def __init__(self, repository: ConversationSessionRepository):
        self._repository = repository
    def list_for_user(self, user_id: uuid.UUID) -> list:
        return self._repository.list_for_user(user_id)

    def resolve(self, user_id: uuid.UUID, session_id: Optional[str]) -> str:
        if not session_id:
            return self._mint_new(user_id)

        try:
            real_id = uuid.UUID(str(session_id))
        except (ValueError, AttributeError, TypeError):
            return str(self._resolve_label(user_id, session_id))

        return self._resolve_real_uuid(user_id, real_id)

    def _mint_new(self, user_id: uuid.UUID) -> str:
        new_id = uuid.uuid4()
        self._repository.create(new_id, user_id)
        return str(new_id)

    def _resolve_real_uuid(self, user_id: uuid.UUID, real_id: uuid.UUID) -> str:
        existing = self._repository.get_by_id(real_id)
        if existing is None:
            self._repository.create(real_id, user_id)
            return str(real_id)
        if existing.user_id != user_id:
            raise ForeignSessionError(real_id)
        self._repository.touch(real_id)
        return str(real_id)

    def _resolve_label(self, user_id: uuid.UUID, label: str) -> uuid.UUID:
        derived = uuid.uuid5(_LABEL_NAMESPACE, f"{user_id}:{label}")
        existing = self._repository.get_by_id(derived)
        if existing is None:
            self._repository.create(derived, user_id)
        else:
            # existing.user_id == user_id is guaranteed here (the
            # namespacing makes a foreign owner impossible for a derived
            # id), so there's nothing to check - just refresh activity.
            self._repository.touch(derived)
        return derived


def build_default_conversation_session_service() -> ConversationSessionService:
    """Mirrors services/trip_plan_service.build_default_trip_plan_service()
    and services/auth_service.build_default_auth_service(): real PostgreSQL
    when reachable, in-memory fallback otherwise, never raising either way.
    """
    from db.base import get_ready_session_factory
    from repositories.conversation_session_repository import (
        InMemoryConversationSessionRepository,
        SqlAlchemyConversationSessionRepository,
    )

    session_factory = get_ready_session_factory()
    if session_factory is None:
        return ConversationSessionService(InMemoryConversationSessionRepository())
    return ConversationSessionService(SqlAlchemyConversationSessionRepository(session_factory))
