"""add user/session ownership to trip_plans

Revision ID: 202608270002
Revises: 202608270001
Create Date: 2026-08-27

AUTHENTICATION, USER OWNERSHIP & SECURE TRIP ACCESS milestone, part 2 of 2 -
the one migration in this milestone that touches a table with real,
pre-existing data, and therefore needs an explicit, documented data-safety
strategy rather than a blind schema change. Per the milestone's own
instructions, this docstring IS that documentation.

WHAT THIS MIGRATION ASSUMES ABOUT EXISTING DATA, AND WHY
----------------------------------------------------------
This revision was authored without live access to the target deployment's
actual PostgreSQL instance (the environment that wrote it has no network
path to a developer's local database) - it could not literally run
`SELECT * FROM trip_plans` first, the way the milestone's instructions
ideally want. It is written defensively so that whatever it finds, it does
the safe thing rather than assume the best case:

  - `trip_plans.session_id` was always written by this application as
    `str(uuid.uuid4())` (see the pre-milestone main.py) - every row this
    app itself has ever created should already BE valid UUID text - but
    this migration does not gamble on that. It backfills a new UUID column
    only for rows whose session_id text actually matches a UUID pattern,
    and leaves the rest NULL rather than aborting the whole migration (see
    the regex-guarded UPDATE below). **Operators should run
    `SELECT session_id FROM trip_plans WHERE session_id !~
    '^[0-9a-fA-F-]{36}$'` themselves before applying this in a real
    environment**, to know ahead of time whether any rows will need manual
    follow-up.

  - No existing row has a `user_id` - full stop, there is no way to derive
    one, and FABRICATING one (e.g. "assign everything to a dev/default
    account") was explicitly ruled out by this milestone's own
    instructions ("do NOT silently associate real user data with an
    arbitrary user"). So `user_id` is added as NULLABLE, and left NULL for
    every pre-existing row.

WHAT THIS MEANS FOR EXISTING ROWS AFTER THIS MIGRATION
--------------------------------------------------------
They are NOT deleted, NOT modified beyond gaining new (NULL) columns, and
their original session_id text is preserved verbatim in the new
`legacy_session_id` column. But every application code path added by this
milestone (services/trip_plan_service.py, repositories/trip_plan_repository.py)
filters by `user_id`, and a NULL user_id can never match an authenticated
caller's real user_id - so these rows are effectively ARCHIVED: present in
the database, visible to a direct SQL query or a future admin tool, but
unreachable through any user-scoped API call. If an operator later wants to
hand a specific legacy trip to a real account, that is a deliberate,
manual, out-of-band decision (e.g. a one-off `UPDATE trip_plans SET
user_id = '<real-uuid>' WHERE id = '<trip-id>'` run by a human who has
confirmed which account it belongs to) - intentionally NOT automated here,
for the same reason this migration doesn't guess an owner itself.

WHY session_id HAS NO FOREIGN KEY TO sessions.id
---------------------------------------------------
`sessions` (see 202608270001) is a brand-new, empty table - no
pre-existing `trip_plans.session_id` value can possibly have a matching
row in it yet. A hard FK constraint would therefore either reject on
migrating (if validated immediately) or need a synthetic backfill of
`sessions` rows - each needing a `user_id` to satisfy that table's own
constraint, which is exactly the "fabricate an owner" problem above, one
table over. Application code (services/session_service.py) enforces the
REAL invariant that matters - "this session_id resolves to a real row
owned by the CURRENTLY AUTHENTICATED caller" - for every new write; a
database FK on this particular column would only add a constraint
legitimate historical data can't satisfy, not extra safety. See
db.models.TripPlanRecord's own docstring for the same note.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "202608270002"
down_revision: Union[str, None] = "202608270001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_UUID_TEXT_PATTERN = r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"


def upgrade() -> None:
    conn = op.get_bind()

    # 1. user_id: nullable, FK'd to users.id. NULL for every pre-existing
    #    row - see this migration's docstring for why that's the correct,
    #    non-fabricating choice, not an oversight.
    op.add_column("trip_plans", sa.Column("user_id", postgresql.UUID(as_uuid=True), sa.ForeignKey("users.id"), nullable=True))

    # 2. Preserve the ORIGINAL session_id text verbatim under a new name,
    #    unconditionally, before doing anything else to it - "do not delete
    #    existing TripPlans" extends to not losing the one identifier they
    #    had, even for the rare row that turns out not to be valid UUID
    #    text (see step 3).
    op.add_column("trip_plans", sa.Column("legacy_session_id", sa.String(length=255), nullable=True))
    conn.execute(sa.text("UPDATE trip_plans SET legacy_session_id = session_id"))

    # 3. New UUID-typed session_id column, backfilled ONLY for rows whose
    #    existing text is actually valid UUID form - every row this
    #    application itself ever wrote should qualify (see this migration's
    #    docstring), but this does not assume that about data it hasn't
    #    seen. Anything that doesn't match is left NULL - archived, not
    #    lost (legacy_session_id still has it) and not corrupted by a
    #    failed cast.
    op.add_column("trip_plans", sa.Column("session_id_uuid", postgresql.UUID(as_uuid=True), nullable=True))
    conn.execute(sa.text(
        f"UPDATE trip_plans SET session_id_uuid = session_id::uuid WHERE session_id ~ '{_UUID_TEXT_PATTERN}'"
    ))

    # 4. Swap the new UUID column into the `session_id` name the rest of
    #    the application (db.models.TripPlanRecord) expects, dropping the
    #    old string column and its index, then recreating the index (and
    #    the two new composite indexes this milestone asks for) against
    #    the new column.
    op.drop_index("ix_trip_plans_session_active", table_name="trip_plans")
    op.drop_column("trip_plans", "session_id")
    op.alter_column("trip_plans", "session_id_uuid", new_column_name="session_id")

    op.create_index("ix_trip_plans_session_active", "trip_plans", ["session_id", "is_active"])
    op.create_index("ix_trip_plans_user_session_active", "trip_plans", ["user_id", "session_id", "is_active"])
    op.create_index("ix_trip_plans_user_destination", "trip_plans", ["user_id", "destination"])


def downgrade() -> None:
    op.drop_index("ix_trip_plans_user_destination", table_name="trip_plans")
    op.drop_index("ix_trip_plans_user_session_active", table_name="trip_plans")
    op.drop_index("ix_trip_plans_session_active", table_name="trip_plans")

    op.alter_column("trip_plans", "session_id", new_column_name="session_id_uuid")
    op.add_column("trip_plans", sa.Column("session_id", sa.String(length=255), nullable=True))
    conn = op.get_bind()
    # Restore the original string form from legacy_session_id where present
    # (every row, pre- or post- this migration, has it), rather than
    # str()-ing the UUID column back (which would differ in case/format
    # from whatever the original text actually was).
    conn.execute(sa.text("UPDATE trip_plans SET session_id = legacy_session_id"))
    op.alter_column("trip_plans", "session_id", nullable=False)

    op.create_index("ix_trip_plans_session_active", "trip_plans", ["session_id", "is_active"])

    op.drop_column("trip_plans", "session_id_uuid")
    op.drop_column("trip_plans", "legacy_session_id")
    op.drop_column("trip_plans", "user_id")
