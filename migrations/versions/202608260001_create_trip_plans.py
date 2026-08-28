"""create trip_plans

Revision ID: 202608260001
Revises:
Create Date: 2026-08-26

Creates the one table this milestone needs (see db/models.py's own
docstring for why this is a hybrid scalar-columns + JSONB-blob shape
rather than a fully normalized schema).
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "202608260001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "trip_plans",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("session_id", sa.String(length=255), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("destination", sa.String(length=500), nullable=False),
        sa.Column("destination_country", sa.String(length=255), nullable=True),
        sa.Column("destination_latitude", sa.Float(), nullable=True),
        sa.Column("destination_longitude", sa.Float(), nullable=True),
        sa.Column("duration_days", sa.Integer(), nullable=True),
        sa.Column("currency", sa.String(length=10), nullable=False, server_default="USD"),
        sa.Column("total_estimated_cost", sa.Float(), nullable=True),
        sa.Column("plan_data", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_trip_plans_session_active", "trip_plans", ["session_id", "is_active"])


def downgrade() -> None:
    op.drop_index("ix_trip_plans_session_active", table_name="trip_plans")
    op.drop_table("trip_plans")
