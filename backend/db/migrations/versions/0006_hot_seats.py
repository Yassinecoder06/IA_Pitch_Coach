"""Investor hot seats: questions from the coach, answered out loud against the clock.

Revision ID: 0006_hot_seats
Revises: 0005_owner_and_apps
"""

import sqlalchemy as sa
from alembic import op

revision = "0006_hot_seats"
down_revision = "0005_owner_and_apps"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "hot_seats",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("profile_id", sa.String(36), sa.ForeignKey("profiles.id", ondelete="CASCADE"), nullable=False),
        sa.Column("title", sa.String(200), nullable=False),
        sa.Column("seconds", sa.Integer, nullable=False),
        sa.Column("questions_json", sa.JSON, nullable=False),
        sa.Column("source", sa.String(80), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_hot_seats_profile_id", "hot_seats", ["profile_id"])
    # No foreign key: SQLite can only add one by rebuilding the table, which would cascade into its segments.
    op.add_column("rehearsals", sa.Column("hot_seat_id", sa.String(36), nullable=True))
    op.create_index("ix_rehearsals_hot_seat_id", "rehearsals", ["hot_seat_id"])


def downgrade() -> None:
    op.drop_index("ix_rehearsals_hot_seat_id", "rehearsals")
    op.drop_column("rehearsals", "hot_seat_id")
    op.drop_table("hot_seats")
