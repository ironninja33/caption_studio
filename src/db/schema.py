"""SQLAlchemy 2.x typed Declarative schema for the Caption Studio DB.

Mirrors §4.2 of docs/plans/claude_autotagger_db.md. All timestamps are
`DateTime(timezone=True)` stored UTC.
"""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean, CheckConstraint, DateTime, Float, ForeignKey, Index, Integer,
    String, Text, UniqueConstraint, text,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Model(Base):
    __tablename__ = "model"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(String, nullable=False)  # 'caption'|'tag'
    provider: Mapped[str] = mapped_column(String, nullable=False)
    name: Mapped[str] = mapped_column(String, nullable=False)
    display_name: Mapped[str | None] = mapped_column(String)
    active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    default_confidence: Mapped[float | None] = mapped_column(Float)
    card_default_confidence: Mapped[float | None] = mapped_column(Float)

    __table_args__ = (
        UniqueConstraint("provider", "name", name="uq_model_provider_name"),
        CheckConstraint("kind IN ('caption','tag')", name="ck_model_kind"),
    )


class UserTag(Base):
    __tablename__ = "user_tag"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    # COLLATE NOCASE on the column makes the unique constraint case-insensitive
    # for SQLite without any custom Python-side logic.
    name: Mapped[str] = mapped_column(
        String(collation="NOCASE"), nullable=False, unique=True
    )
    # 'whitelist' (canonical name + autotag runs auto-promote matching raws)
    # or 'individually_accepted' (canonical name only — every per-image
    # acceptance is explicit; autotag runs leave matching raws as
    # 'unmatched'). The mapping table points at user_tags of either tier;
    # the resolver consults this field to decide what to do.
    tier: Mapped[str] = mapped_column(
        String, nullable=False, default="whitelist",
        server_default="whitelist",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    __table_args__ = (
        CheckConstraint(
            "tier IN ('whitelist', 'individually_accepted')",
            name="ck_user_tag_tier",
        ),
        Index("ix_user_tag_tier", "tier"),
    )


class AutotagMapping(Base):
    __tablename__ = "autotag_mapping"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_tag_id: Mapped[int] = mapped_column(
        ForeignKey("user_tag.id", ondelete="CASCADE"), nullable=False
    )
    raw_tag: Mapped[str] = mapped_column(String(collation="NOCASE"), nullable=False)
    source_model_id: Mapped[int | None] = mapped_column(
        ForeignKey("model.id", ondelete="SET NULL")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    __table_args__ = (
        UniqueConstraint(
            "raw_tag", "source_model_id",
            name="uq_autotag_mapping_raw_model",
        ),
        # Partial unique index — SQLite treats NULLs as distinct in plain
        # UNIQUE constraints, so we add this to enforce one global mapping
        # per raw_tag (the v1 policy from §3.3).
        Index(
            "uq_autotag_mapping_raw_any_model",
            "raw_tag",
            unique=True,
            sqlite_where=text("source_model_id IS NULL"),
        ),
        Index("ix_autotag_mapping_raw_tag", "raw_tag"),
    )


class ImageRecord(Base):
    __tablename__ = "image_record"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    image_hash: Mapped[str] = mapped_column(String, nullable=False, unique=True)
    last_path: Mapped[str | None] = mapped_column(Text)
    first_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    last_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)


class ImageTag(Base):
    __tablename__ = "image_tag"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    image_id: Mapped[int] = mapped_column(
        ForeignKey("image_record.id", ondelete="CASCADE"), nullable=False
    )
    tag_text: Mapped[str] = mapped_column(String, nullable=False)
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    origin: Mapped[str] = mapped_column(String, nullable=False)
    # Per-image tag state (the six-state refactor). The CHECK constraint
    # below applies to fresh databases via create_all; existing databases
    # get the column via bootstrap's ALTER TABLE migration WITHOUT the
    # constraint. App-level code in image_tag_repo / tag_state_service
    # enforces valid values regardless. Phase-5 cleanup will rebuild the
    # table to add the CHECK constraint to existing DBs.
    #
    # Valid values:
    #   'manual'                 — user-typed, in .txt
    #   'whitelist'              — autotag matched user_tag, in .txt
    #   'individually_accepted'  — autotag accepted per image, in .txt
    #   'individually_blocked'   — autotag rejected per image, NOT in .txt
    #   'unmatched'              — autotag candidate, NOT in .txt
    state: Mapped[str] = mapped_column(
        String, nullable=False, default="manual", server_default="manual",
    )
    source_model_id: Mapped[int | None] = mapped_column(
        ForeignKey("model.id", ondelete="SET NULL")
    )
    user_tag_id: Mapped[int | None] = mapped_column(
        ForeignKey("user_tag.id", ondelete="SET NULL")
    )
    raw_tag: Mapped[str | None] = mapped_column(String)
    # Confidence score from the tagger model for autotag-origin rows. NULL
    # for user-origin tags (no model produced them) and for autotag rows
    # written before this column existed (the user re-runs the tagger to
    # repopulate). Used to sort matched autotags in DESC probability order.
    confidence: Mapped[float | None] = mapped_column(Float)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    __table_args__ = (
        CheckConstraint(
            "origin IN ('user','autotag','autotag-harmonized')",
            name="ck_image_tag_origin",
        ),
        CheckConstraint(
            "state IN ('manual','whitelist','individually_accepted',"
            "'individually_blocked','unmatched')",
            name="ck_image_tag_state",
        ),
        Index("ix_image_tag_image", "image_id"),
        Index("ix_image_tag_image_state", "image_id", "state"),
        Index("ix_image_tag_user_tag", "user_tag_id"),
    )


class ImageCaptionCurrent(Base):
    __tablename__ = "image_caption_current"
    image_id: Mapped[int] = mapped_column(
        ForeignKey("image_record.id", ondelete="CASCADE"), primary_key=True
    )
    text: Mapped[str] = mapped_column(Text, nullable=False)
    source_model_id: Mapped[int | None] = mapped_column(
        ForeignKey("model.id", ondelete="SET NULL")
    )
    origin: Mapped[str] = mapped_column(String, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    __table_args__ = (
        CheckConstraint(
            "origin IN ('user','auto')",
            name="ck_image_caption_current_origin",
        ),
    )


class ImageCaptionRevision(Base):
    __tablename__ = "image_caption_revision"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    image_id: Mapped[int] = mapped_column(
        ForeignKey("image_record.id", ondelete="CASCADE"), nullable=False
    )
    text: Mapped[str] = mapped_column(Text, nullable=False)
    source_model_id: Mapped[int | None] = mapped_column(
        ForeignKey("model.id", ondelete="SET NULL")
    )
    origin: Mapped[str] = mapped_column(String, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    __table_args__ = (
        Index("ix_image_caption_revision_image", "image_id"),
    )


class ImageTagRevision(Base):
    __tablename__ = "image_tag_revision"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    image_id: Mapped[int] = mapped_column(
        ForeignKey("image_record.id", ondelete="CASCADE"), nullable=False
    )
    snapshot_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False
    )

    __table_args__ = (
        Index("ix_image_tag_revision_image", "image_id"),
    )


class ImageTagLineage(Base):
    """Append-only audit log of per-image tag state transitions.

    Written by tag_state_service on every state change. Used later for
    dataset metrics, autotagger evaluation, and the "should-be-whitelisted /
    should-be-blocked" suggestions in the harmonization settings tab.

    `from_state=NULL` ⇒ row was created (e.g. ingestion / tagger emission).
    `to_state=NULL`   ⇒ row was deleted.
    """
    __tablename__ = "image_tag_lineage"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    image_id: Mapped[int] = mapped_column(
        ForeignKey("image_record.id", ondelete="CASCADE"), nullable=False,
    )
    tag_text: Mapped[str] = mapped_column(String, nullable=False)
    from_state: Mapped[str | None] = mapped_column(String)
    to_state: Mapped[str | None] = mapped_column(String)
    raw_tag: Mapped[str | None] = mapped_column(String)
    source_model_id: Mapped[int | None] = mapped_column(
        ForeignKey("model.id", ondelete="SET NULL"),
    )
    confidence: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False,
    )

    __table_args__ = (
        Index("ix_lineage_image", "image_id"),
        Index("ix_lineage_created", "created_at"),
        Index("ix_lineage_tag_text", "tag_text"),
    )


class ImageProcessingState(Base):
    __tablename__ = "image_processing_state"
    image_id: Mapped[int] = mapped_column(
        ForeignKey("image_record.id", ondelete="CASCADE"), primary_key=True
    )
    tagged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    user_tagged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    autotagged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    captioned_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    autocaptioned_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # When the user last visually reviewed this image (made it the active
    # thumbnail for ≥2 seconds). The badge in the thumbnail pane shows a
    # checkmark only while `reviewed_at` is newer than the most recent
    # autotag/autocaption event — a fresh autotag run "expires" the badge
    # so the user knows there's something new to look at.
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_autotag_model: Mapped[int | None] = mapped_column(
        ForeignKey("model.id", ondelete="SET NULL")
    )
    last_caption_model: Mapped[int | None] = mapped_column(
        ForeignKey("model.id", ondelete="SET NULL")
    )


class AutotagIgnore(Base):
    """Globally-ignored raw autotags.

    Any raw tag whose lowercased form matches a row here is dropped from
    the tagger pipeline before harmonization, so it neither becomes a
    matched autotag nor an unmatched one. Use this for junk tags
    (e.g. `score_9_up`, `aesthetic`) that the user never wants to see
    surfaced as a vocabulary decision.
    """
    __tablename__ = "autotag_ignore"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    raw_tag: Mapped[str] = mapped_column(
        String(collation="NOCASE"), nullable=False, unique=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False,
    )


class ImageUnmatchedDismissed(Base):
    """Per-image "user already decided not to keep this raw" markers.

    Inserted whenever the user deletes a specific raw from a specific
    image's unmatched list, OR accepts it as a single-image user_tag
    (via the `a` shortcut). On the next tagger run for that image, the
    raw is filtered out before harmonization so it doesn't reappear.

    Scope is per-image on purpose: the autotagger may be wrong on one
    image but useful on another for the same raw.
    """
    __tablename__ = "image_unmatched_dismissed"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    image_id: Mapped[int] = mapped_column(
        ForeignKey("image_record.id", ondelete="CASCADE"), nullable=False,
    )
    raw_tag: Mapped[str] = mapped_column(String, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, nullable=False,
    )

    __table_args__ = (
        UniqueConstraint(
            "image_id", "raw_tag", name="uq_dismissed_image_raw",
        ),
        Index("ix_dismissed_image", "image_id"),
    )
