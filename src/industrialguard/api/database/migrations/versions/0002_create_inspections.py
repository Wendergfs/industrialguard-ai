"""Add inspection and batch records.

Revision ID: 0002_create_inspections
Revises: 0001_create_predictions
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002_create_inspections"
down_revision: str | None = "0001_create_predictions"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "inspection_batches",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("total", sa.Integer(), nullable=False),
        sa.Column("succeeded", sa.Integer(), nullable=False),
        sa.Column("failed", sa.Integer(), nullable=False),
    )
    op.create_index(
        "ix_inspection_batches_created_at", "inspection_batches", ["created_at"]
    )

    op.create_table(
        "inspections",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column(
            "batch_id",
            sa.String(length=36),
            sa.ForeignKey("inspection_batches.id"),
            nullable=True,
        ),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("filename", sa.String(length=255), nullable=False),
        sa.Column("category", sa.String(length=64), nullable=False),
        sa.Column("model_name", sa.String(length=128), nullable=False),
        sa.Column("model_version", sa.String(length=64), nullable=False),
        sa.Column("inference_profile", sa.String(length=32), nullable=False),
        sa.Column("decision", sa.String(length=16), nullable=True),
        sa.Column("anomaly_score", sa.Float(), nullable=True),
        sa.Column("threshold", sa.Float(), nullable=True),
        sa.Column("uncertainty", sa.JSON(), nullable=True),
        sa.Column("latency_ms", sa.Float(), nullable=True),
        sa.Column("image_path", sa.String(length=512), nullable=True),
        sa.Column("anomaly_map_path", sa.String(length=512), nullable=True),
        sa.Column("anomaly_map", sa.JSON(), nullable=True),
        sa.Column("defect_regions", sa.JSON(), nullable=True),
        sa.Column("checkpoint_sha256", sa.JSON(), nullable=True),
        sa.Column("calibration_sha256", sa.String(length=64), nullable=True),
        sa.Column("synthetic", sa.Boolean(), nullable=False),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False),
        sa.Column("error_code", sa.String(length=64), nullable=True),
    )
    for column in ("created_at", "category", "decision", "model_name", "batch_id"):
        op.create_index(f"ix_inspections_{column}", "inspections", [column])


def downgrade() -> None:
    for column in ("batch_id", "model_name", "decision", "category", "created_at"):
        op.drop_index(f"ix_inspections_{column}", table_name="inspections")
    op.drop_table("inspections")
    op.drop_index("ix_inspection_batches_created_at", table_name="inspection_batches")
    op.drop_table("inspection_batches")
