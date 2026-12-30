"""add_deployment_monitoring_prep_fields

Revision ID: a1b2c3d4e5f6
Revises: 895256767cd7
Create Date: 2026-12-26 19:38:00.000000

"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = "a1b2c3d4e5f6"
down_revision: Union[str, Sequence[str], None] = "895256767cd7"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "deployments",
        sa.Column(
            "monitoring_enabled",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
    )
    op.add_column(
        "deployments",
        sa.Column("reference_dataset_uri", sa.String(length=512), nullable=True),
    )
    op.add_column(
        "deployments",
        sa.Column("drift_status", sa.String(length=32), nullable=True),
    )
    op.add_column(
        "deployments",
        sa.Column("performance_status", sa.String(length=32), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("deployments", "performance_status")
    op.drop_column("deployments", "drift_status")
    op.drop_column("deployments", "reference_dataset_uri")
    op.drop_column("deployments", "monitoring_enabled")
