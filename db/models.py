"""The trip_plans ORM table.

Schema shape - a hybrid, chosen deliberately over either extreme:

  - A handful of plain scalar columns (session_id, destination,
    duration_days, currency, total_estimated_cost, is_active, version,
    timestamps) that the app actually needs to QUERY or FILTER on
    ("the active trip for this session") - these get real indexes.
  - One JSON/JSONB column (`plan_data`) holding the FULL serialized
    TripPlan (request, every day, every activity, budget breakdown,
    weather, sources, validation warnings) - so the Pydantic model is the
    single source of truth for the plan's shape, and this table never
    needs a migration just because TripPlan gained a new nested field.

A fully normalized schema (separate tables for days/activities/sources)
was considered and rejected for this milestone: "clean repository/service
layer" is satisfied by the repository interface
(repositories/trip_plan_repository.py) hiding this choice from every
caller, and a normalized schema would need its own migration every time
the nested Pydantic shape changes, which contradicts "the TripPlan is now
the source of truth." This can be split into normalized tables later
without touching a single caller, if querying INTO the nested data (e.g.
"find all trips with a restaurant on day 2") is ever needed - nothing
about the repository's public interface would have to change.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import CHAR, Boolean, DateTime, Float, ForeignKey, Index, Integer, String
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column
from sqlalchemy.types import JSON, TypeDecorator

from db.base import Base


class GUID(TypeDecorator):
    """Platform-independent UUID column: Postgres's native UUID type in
    production, a plain CHAR(36) string on SQLite (used only by this
    project's offline repository tests - see
    db.base.make_sqlite_session_factory). The exact same ORM model and
    exact same repository SQL run against both - there is no second,
    SQLite-only schema definition to keep in sync.
    """

    impl = CHAR
    cache_ok = True

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            return dialect.type_descriptor(PG_UUID(as_uuid=True))
        return dialect.type_descriptor(CHAR(36))

    def process_bind_param(self, value, dialect):
        if value is None:
            return value
        if dialect.name == "postgresql":
            return value  # PG_UUID(as_uuid=True) handles uuid.UUID natively
        return str(value)

    def process_result_value(self, value, dialect):
        if value is None:
            return value
        return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))


class TripPlanRecord(Base):
    """AUTHENTICATION, USER OWNERSHIP & SECURE TRIP ACCESS milestone note:

    `user_id` and `session_id` together are the ownership boundary every
    read/write in repositories/trip_plan_repository.py is scoped by -
    "knowing a trip's id" is deliberately NEVER sufficient on its own (see
    that module's docstring). `user_id` is nullable ONLY to accommodate
    rows written before this milestone existed (see the
    202608270001_add_user_ownership migration's docstring for exactly why
    those legacy rows are kept, not deleted or fabricated-into-ownership,
    and are simply unreachable through any user-scoped query going
    forward). Every row created by the CURRENT application code always
    populates it - see services/trip_plan_service.py.create_trip().

    `session_id` changed type from a free-form String(255) to this same
    GUID() column real `sessions.id` primary keys use, but deliberately has
    NO ForeignKey() to `sessions.id` declared - see that migration's
    docstring for why a hard FK here can't be satisfied by legitimate
    pre-migration data without fabricating a `sessions` row (and an owner
    for it) that never really existed. The actual invariant that matters -
    "a session_id used in a request must resolve to a real `sessions` row
    owned by the authenticated user" - is enforced at the application layer
    by services/session_service.ConversationSessionService for every new
    write, which is a stronger guarantee than a database FK could give
    anyway (a FK can't check "owned by the CURRENTLY AUTHENTICATED user").
    """

    __tablename__ = "trip_plans"
    __table_args__ = (
        # Legacy index from before this milestone - still useful for any
        # pre-migration (user_id IS NULL) row lookup by session_id alone.
        Index("ix_trip_plans_session_active", "session_id", "is_active"),
        # The query load_active_trip()/get_active_for_session() actually
        # runs on every authenticated /query request that might be a
        # modification or retrieval - see
        # repositories/trip_plan_repository.py.
        Index("ix_trip_plans_user_session_active", "user_id", "session_id", "is_active"),
        # Backs find_trips_by_destination()'s "does this user already have
        # a Goa trip, and how many" disambiguation lookup (see
        # main.py._try_itinerary_retrieval) - one user's trips, filtered by
        # destination.
        Index("ix_trip_plans_user_destination", "user_id", "destination"),
    )

    id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True)
    user_id: Mapped[uuid.UUID | None] = mapped_column(GUID(), ForeignKey("users.id"), nullable=True)
    # Declared NOT NULL here because every row this application's own code
    # ever writes has one (repositories/trip_plan_repository.py's
    # _record_values() raises before writing otherwise) - that's what a
    # fresh SQLite test database built from this model (Base.metadata.
    # create_all(), used by every test in this suite) actually enforces.
    # The REAL Postgres column, per the 202608270002_add_trip_ownership
    # migration, is left nullable at the DB level purely to tolerate a
    # pre-migration legacy row whose original session_id text couldn't be
    # safely cast to UUID (extremely unlikely, but the migration doesn't
    # gamble on it - see that migration's own docstring). This is a
    # deliberate, documented, narrow divergence between the ORM model and
    # the literal Postgres DDL for that one pre-existing-data edge case;
    # it does not affect any row this application itself creates.
    session_id: Mapped[uuid.UUID] = mapped_column(GUID(), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)

    destination: Mapped[str] = mapped_column(String(500), nullable=False)
    destination_country: Mapped[str | None] = mapped_column(String(255), nullable=True)
    destination_latitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    destination_longitude: Mapped[float | None] = mapped_column(Float, nullable=True)
    duration_days: Mapped[int | None] = mapped_column(Integer, nullable=True)
    currency: Mapped[str] = mapped_column(String(10), nullable=False, default="USD")
    total_estimated_cost: Mapped[float | None] = mapped_column(Float, nullable=True)

    # The full TripPlan, exactly as schemas.trip.TripPlan.model_dump(mode="json")
    # produces it - see repositories/trip_plan_repository.py's
    # _record_from_plan/_plan_from_record for the round trip.
    plan_data: Mapped[dict] = mapped_column(JSON().with_variant(JSONB, "postgresql"), nullable=False)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


# ---------------------------------------------------------------------------
# AUTHENTICATION, USER OWNERSHIP & SECURE TRIP ACCESS milestone
# ---------------------------------------------------------------------------
#
# Three tables, three DIFFERENT kinds of "session"-shaped thing - deliberately
# never merged, because they answer three different questions:
#
#   UserRecord               - "who is this person?" (identity + credentials)
#   ConversationSessionRecord - "which conversation/trip-planning thread is
#                                this?" (what main.py's QueryRequest.session_id
#                                has always meant - a chat thread, NOT a
#                                security boundary by itself)
#   AuthSessionRecord         - "is the browser making this request currently
#                                logged in, and as whom?" (the thing behind
#                                the HttpOnly auth cookie - a SECURITY
#                                boundary, unrelated to which conversation is
#                                open)
#
# A user can have many ConversationSessionRecords (many trips, over time -
# see the class docstring) and, independently, many AuthSessionRecords (e.g.
# logged in on a laptop AND a phone at once) - neither one is a subtype of
# the other.


class UserRecord(Base):
    """One registered account. `password_hash` is a bcrypt hash (see
    auth/security.py) - the plaintext password is never stored, logged, or
    returned by any endpoint (see schemas/auth.UserPublic, which
    structurally excludes this field from every API response).
    """

    __tablename__ = "users"
    __table_args__ = (Index("ix_users_email", "email", unique=True),)

    id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True)
    email: Mapped[str] = mapped_column(String(320), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    # "user" | "admin" - see services/auth_service.py for the small, fixed
    # set of valid values. Plain String rather than a DB-level ENUM so
    # adding a future role never needs a migration - RBAC enforcement lives
    # in application code (main.py's require_admin dependency), exactly
    # like this project's existing "ownership is an application-layer
    # concern, not something the schema alone can express" philosophy (see
    # repositories/trip_plan_repository.py's docstring).
    role: Mapped[str] = mapped_column(String(20), nullable=False, default="user")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class ConversationSessionRecord(Base):
    """A conversation/trip-planning thread - what `session_id` has always
    meant in QueryRequest (see main.py). Every ConversationSessionRecord
    belongs to EXACTLY ONE user (session ownership - see
    services/session_service.ConversationSessionService), and a TripPlan
    created within it inherits that same user_id (see
    services/trip_plan_service.py.create_trip()) - this is the
    User -> Session -> TripPlan chain the milestone's target relationship
    describes.
    """

    __tablename__ = "sessions"
    __table_args__ = (Index("ix_sessions_user", "user_id"),)

    id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True)
    user_id: Mapped[uuid.UUID] = mapped_column(GUID(), ForeignKey("users.id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_active_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

class ConversationMessageRecord(Base):
    """One user-visible turn in a conversation.

    Only the user's submitted question and the final assistant answer are
    persisted for frontend history. Internal LangGraph tool messages and
    reasoning content are intentionally not stored here.
    """

    __tablename__ = "conversation_messages"

    __table_args__ = (
        Index(
            "ix_conversation_messages_session_created",
            "session_id",
            "created_at",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        GUID(),
        primary_key=True,
    )

    session_id: Mapped[uuid.UUID] = mapped_column(
        GUID(),
        ForeignKey("sessions.id"),
        nullable=False,
    )

    role: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )

    content: Mapped[str] = mapped_column(
        String(),
        nullable=False,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

class AuthSessionRecord(Base):
    """The server-backed record behind the HttpOnly authentication cookie
    (see main.py's _set_auth_cookie / services/auth_service.py). Only a
    SHA-256 hash of the opaque token is stored (`token_hash`) - never the
    token itself - so a database read/leak alone can never be replayed as a
    valid cookie value, mirroring `password_hash` never storing a plaintext
    password.

    Logout (`revoked_at` set) is a REAL server-side invalidation, not just
    "the browser forgot the cookie": a token that's already been read out of
    a request and revoked a moment later is rejected by
    services/auth_service.py.get_user_for_token() on its very next use, even
    though a signed/stateless token (e.g. a bare JWT) could not be revoked
    before its own expiry without a separate blocklist. This table IS that
    blocklist, and also the primary lookup store - there's no separate
    "valid tokens" list to keep in sync.
    """

    __tablename__ = "auth_sessions"
    __table_args__ = (Index("ix_auth_sessions_token_hash", "token_hash", unique=True),)

    id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True)
    user_id: Mapped[uuid.UUID] = mapped_column(GUID(), ForeignKey("users.id"), nullable=False)
    token_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
