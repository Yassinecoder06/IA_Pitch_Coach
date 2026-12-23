"""Pitch language: a per-profile choice (en, fr or auto) and the language each rehearsal was spoken in.

Revision ID: 0004_language
Revises: 0003_privacy_settings
"""

import sqlalchemy as sa
from alembic import op

revision = "0004_language"
down_revision = "0003_privacy_settings"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("profiles") as batch:
        batch.add_column(sa.Column("language", sa.String(8), nullable=False, server_default="en"))
    with op.batch_alter_table("rehearsals") as batch:
        batch.add_column(sa.Column("language", sa.String(8), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("rehearsals") as batch:
        batch.drop_column("language")
    with op.batch_alter_table("profiles") as batch:
        batch.drop_column("language")
