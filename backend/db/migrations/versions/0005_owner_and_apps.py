"""The passphrase and privacy choices move to the owner's profile; chat-app connections.

Revision ID: 0005_owner_and_apps
Revises: 0004_language

Tables of the retired local setup (app_owner, ai_providers, sessions...) are left in place, so no data is lost.
"""

import sqlalchemy as sa
from alembic import op

revision = "0005_owner_and_apps"
down_revision = "0004_language"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("profiles") as batch:
        batch.add_column(sa.Column("passphrase_hash", sa.Text, nullable=True))
        batch.add_column(sa.Column("keep_recordings", sa.Boolean, nullable=False, server_default=sa.true()))
        batch.add_column(sa.Column("recording_retention_days", sa.Integer, nullable=True))
    # The passphrase that unlocked the install keeps working, for the profile that was used last.
    op.execute(
        "UPDATE profiles SET passphrase_hash = (SELECT passphrase_hash FROM app_owner WHERE id = 1) "
        "WHERE id = (SELECT id FROM profiles ORDER BY last_used_at DESC NULLS LAST, created_at LIMIT 1)"
    )
    # The old install-wide privacy choice becomes each existing profile's own.
    op.execute(
        "UPDATE profiles SET keep_recordings = (SELECT keep_recordings FROM app_settings WHERE id = 1), "
        "recording_retention_days = (SELECT recording_retention_days FROM app_settings WHERE id = 1) "
        "WHERE EXISTS (SELECT 1 FROM app_settings WHERE id = 1)"
    )
    op.create_table(
        "oauth_clients",
        sa.Column("client_id", sa.String(80), primary_key=True),
        sa.Column("info_json", sa.JSON, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "oauth_grants",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("kind", sa.String(8), nullable=False),
        sa.Column("client_id", sa.String(80), sa.ForeignKey("oauth_clients.client_id", ondelete="CASCADE"), nullable=False),
        sa.Column("profile_id", sa.String(36), sa.ForeignKey("profiles.id", ondelete="CASCADE"), nullable=True),
        sa.Column("data_json", sa.JSON, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_oauth_grants_profile_id", "oauth_grants", ["profile_id"])


def downgrade() -> None:
    op.drop_table("oauth_grants")
    op.drop_table("oauth_clients")
    with op.batch_alter_table("profiles") as batch:
        for col in ("recording_retention_days", "keep_recordings", "passphrase_hash"):
            batch.drop_column(col)
