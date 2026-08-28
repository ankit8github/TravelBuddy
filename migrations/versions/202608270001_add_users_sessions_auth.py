"""add users, sessions (conversations), and auth_sessions

Revision ID: 202608270001
Revises: 202608260001
Create Date: 2026-08-27

AUTHENTICATION, USER OWNERSHIP & SECURE TRIP ACCESS milestone, part 1 of 2.

Three brand-new tables - no existing data is touched by this revision at
all (see 202608270002_add_trip_ownership.py for the trip_plans changes,
which DO need to consider existing rows):

  - users             - registered accounts (see db.models.UserRecord)
  - sessions          - conversation/trip-planning threads, each owned by
                         exactly one user (see db.models.ConversationSessionRecord)
  - auth_sessions     - server-backed records behind the HttpOnly auth
                         cookie (see db.models.AuthSessionRecord)

Split into its own revision (rather than combined with the trip_plans
changes) because THIS part is risk-free on any existing database - it only
creates new, empty tables - while the trip_plans migration requires a
deliberate, documented data-safety decision. Running them as two revisions
means a reviewer (or `alembic history`) sees that distinction directly in
the migration list, not buried in one big diff.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "202608270001"
down_revision: Union[str, None] = "202608260001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("email", sa.String(length=320), nullable=False),
        sa.Column("password_hash", sa.String(length=255), nullable=False),
        sa.Column("role", sa.String(length=20), nullable=False, server_default="user"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_users_email", "users", ["email"], unique=True)

    op.create_table(
        "sessions",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_active_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_sessions_user", "sessions", ["user_id"])

    op.create_table(
        "auth_sessions",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("user_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("token_hash", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_auth_sessions_token_hash", "auth_sessions", ["token_hash"], unique=True)


def downgrade() -> None:
    op.drop_index("ix_auth_sessions_token_hash", table_name="auth_sessions")
    op.drop_table("auth_sessions")
    op.drop_index("ix_sessions_user", table_name="sessions")
    op.drop_table("sessions")
    op.drop_index("ix_users_email", table_name="users")
    op.drop_table("users")
