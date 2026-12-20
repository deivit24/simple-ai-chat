"""message branches, conversation summaries, feedback

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-19
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("messages", sa.Column("parent_id", sa.Uuid(), nullable=True))
    op.create_foreign_key(None, "messages", "messages", ["parent_id"], ["id"], ondelete="CASCADE")
    op.create_index(op.f("ix_messages_parent_id"), "messages", ["parent_id"], unique=False)
    # Existing conversations become one branch: each message's parent is the one before it.
    op.execute(
        """
        UPDATE messages SET parent_id = ordered.previous_id
        FROM (
            SELECT id, lag(id) OVER (
                PARTITION BY conversation_id ORDER BY created_at, id
            ) AS previous_id
            FROM messages
        ) AS ordered
        WHERE messages.id = ordered.id AND ordered.previous_id IS NOT NULL
        """
    )
    op.add_column("messages", sa.Column("retrieval_error", sa.Text(), nullable=True))

    op.add_column("conversations", sa.Column("summary", sa.Text(), nullable=True))
    op.add_column("conversations", sa.Column("summary_upto_message_id", sa.Uuid(), nullable=True))

    op.create_table(
        "message_feedback",
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("message_id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("rating", sa.SmallInteger(), nullable=False),
        sa.Column("comment", sa.Text(), nullable=True),
        sa.CheckConstraint("rating IN (-1, 1)", name="ck_message_feedback_rating"),
        sa.ForeignKeyConstraint(["message_id"], ["messages.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("message_id", "user_id"),
    )
    op.create_index(
        op.f("ix_message_feedback_user_id"), "message_feedback", ["user_id"], unique=False
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_message_feedback_user_id"), table_name="message_feedback")
    op.drop_table("message_feedback")
    op.drop_column("conversations", "summary_upto_message_id")
    op.drop_column("conversations", "summary")
    op.drop_column("messages", "retrieval_error")
    op.drop_index(op.f("ix_messages_parent_id"), table_name="messages")
    op.drop_constraint("messages_parent_id_fkey", "messages", type_="foreignkey")
    op.drop_column("messages", "parent_id")
