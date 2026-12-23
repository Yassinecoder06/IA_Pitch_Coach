"""ORM models for AI Pitch Coach."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

import sqlalchemy as sa
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from backend.db.types import JSONType, UTCDateTime, utcnow


def new_id() -> str:
    return str(uuid.uuid4())


def iso(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() if value else None


class Base(DeclarativeBase):
    pass


class Profile(Base):
    """The owner, who has the passphrase. Every deck, take, goal and game run belongs to them.
    Databases from the old local version may hold more profiles; those are kept but not shown."""

    __tablename__ = "profiles"

    id: Mapped[str] = mapped_column(sa.String(36), primary_key=True, default=new_id)
    passphrase_hash: Mapped[Optional[str]] = mapped_column(sa.Text, nullable=True)
    name: Mapped[str] = mapped_column(sa.String(80))
    color: Mapped[str] = mapped_column(sa.String(16), default="#a855f7")  # name and color: unused, kept for old rows
    language: Mapped[str] = mapped_column(sa.String(8), default="en", server_default="en")  # en | fr | auto
    keep_recordings: Mapped[bool] = mapped_column(sa.Boolean, default=True, server_default=sa.true())
    recording_retention_days: Mapped[Optional[int]] = mapped_column(sa.Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    last_used_at: Mapped[Optional[datetime]] = mapped_column(UTCDateTime, nullable=True)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "language": self.language or "en",
            "keep_recordings": self.keep_recordings,
            "recording_retention_days": self.recording_retention_days,
            "created_at": iso(self.created_at),
        }


class OAuthClient(Base):
    """A chat app (Claude, ChatGPT...) that registered itself to connect."""

    __tablename__ = "oauth_clients"

    client_id: Mapped[str] = mapped_column(sa.String(80), primary_key=True)
    info_json: Mapped[Dict[str, Any]] = mapped_column(JSONType)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)


class OAuthGrant(Base):
    """A pending consent request, one-time code, access token or refresh token. Secrets are stored hashed."""

    __tablename__ = "oauth_grants"

    id: Mapped[str] = mapped_column(sa.String(64), primary_key=True)  # sha256 of the secret
    kind: Mapped[str] = mapped_column(sa.String(8))  # request | code | access | refresh
    client_id: Mapped[str] = mapped_column(sa.String(80), sa.ForeignKey("oauth_clients.client_id", ondelete="CASCADE"))
    profile_id: Mapped[Optional[str]] = mapped_column(
        sa.String(36), sa.ForeignKey("profiles.id", ondelete="CASCADE"), nullable=True, index=True
    )
    data_json: Mapped[Dict[str, Any]] = mapped_column(JSONType, default=dict)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    expires_at: Mapped[datetime] = mapped_column(UTCDateTime)


class Deck(Base):
    """A presentation: uploaded (PDF/PPTX), typed as an outline, or written by the chat assistant."""

    __tablename__ = "decks"

    id: Mapped[str] = mapped_column(sa.String(36), primary_key=True, default=new_id)
    profile_id: Mapped[str] = mapped_column(sa.String(36), sa.ForeignKey("profiles.id", ondelete="CASCADE"), index=True)
    title: Mapped[str] = mapped_column(sa.String(200))
    source: Mapped[str] = mapped_column(sa.String(16))  # pdf | pptx | outline | ai
    brief_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSONType, nullable=True)
    critique_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSONType, nullable=True)
    file_path: Mapped[Optional[str]] = mapped_column(sa.Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, onupdate=utcnow)

    slides: Mapped[List["Slide"]] = relationship(
        back_populates="deck", cascade="all, delete-orphan", passive_deletes=True, order_by="Slide.idx"
    )


class Slide(Base):
    __tablename__ = "slides"

    id: Mapped[str] = mapped_column(sa.String(36), primary_key=True, default=new_id)
    deck_id: Mapped[str] = mapped_column(sa.String(36), sa.ForeignKey("decks.id", ondelete="CASCADE"), index=True)
    idx: Mapped[int] = mapped_column(sa.Integer)
    kind: Mapped[Optional[str]] = mapped_column(sa.String(24), nullable=True)  # hook, problem, ... (AI decks)
    title: Mapped[str] = mapped_column(sa.Text, default="")
    bullets_json: Mapped[List[str]] = mapped_column(JSONType, default=list)
    notes: Mapped[str] = mapped_column(sa.Text, default="")
    text: Mapped[str] = mapped_column(sa.Text, default="")  # text extracted from an uploaded page
    image_path: Mapped[Optional[str]] = mapped_column(sa.Text, nullable=True)
    time_budget_sec: Mapped[Optional[int]] = mapped_column(sa.Integer, nullable=True)

    deck: Mapped[Deck] = relationship(back_populates="slides")


class Rehearsal(Base):
    """One recorded attempt at a talk, with its analysis."""

    __tablename__ = "rehearsals"

    id: Mapped[str] = mapped_column(sa.String(36), primary_key=True, default=new_id)
    profile_id: Mapped[str] = mapped_column(sa.String(36), sa.ForeignKey("profiles.id", ondelete="CASCADE"), index=True)
    deck_id: Mapped[Optional[str]] = mapped_column(
        sa.String(36), sa.ForeignKey("decks.id", ondelete="SET NULL"), nullable=True, index=True
    )
    title: Mapped[str] = mapped_column(sa.String(200), default="Rehearsal")
    status: Mapped[str] = mapped_column(sa.String(16), default="recording")  # recording|processing|done|failed
    progress: Mapped[Optional[str]] = mapped_column(sa.String(80), nullable=True)
    target_seconds: Mapped[Optional[int]] = mapped_column(sa.Integer, nullable=True)
    duration_sec: Mapped[Optional[float]] = mapped_column(sa.Float, nullable=True)
    transcript: Mapped[Optional[str]] = mapped_column(sa.Text, nullable=True)
    words_json: Mapped[Optional[List[Dict[str, Any]]]] = mapped_column(JSONType, nullable=True)
    metrics_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSONType, nullable=True)
    sensors_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSONType, nullable=True)
    cues_json: Mapped[Optional[List[Dict[str, Any]]]] = mapped_column(JSONType, nullable=True)
    judge_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSONType, nullable=True)
    scores_json: Mapped[Optional[Dict[str, float]]] = mapped_column(JSONType, nullable=True)
    overall_score: Mapped[Optional[float]] = mapped_column(sa.Float, nullable=True)
    audio_path: Mapped[Optional[str]] = mapped_column(sa.Text, nullable=True)
    language: Mapped[Optional[str]] = mapped_column(sa.String(8), nullable=True)  # spoken language, e.g. "fr"
    error: Mapped[Optional[str]] = mapped_column(sa.Text, nullable=True)
    hot_seat_id: Mapped[Optional[str]] = mapped_column(sa.String(36), nullable=True, index=True)  # set: answers to a hot seat, not a take
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)
    completed_at: Mapped[Optional[datetime]] = mapped_column(UTCDateTime, nullable=True)

    segments: Mapped[List["RehearsalSlideSegment"]] = relationship(
        back_populates="rehearsal", cascade="all, delete-orphan", passive_deletes=True,
        order_by="RehearsalSlideSegment.start_sec",
    )


class RehearsalSlideSegment(Base):
    """Time spent on one slide during a rehearsal, with per-slide metrics."""

    __tablename__ = "rehearsal_slide_segments"

    id: Mapped[str] = mapped_column(sa.String(36), primary_key=True, default=new_id)
    rehearsal_id: Mapped[str] = mapped_column(
        sa.String(36), sa.ForeignKey("rehearsals.id", ondelete="CASCADE"), index=True
    )
    slide_idx: Mapped[int] = mapped_column(sa.Integer)
    start_sec: Mapped[float] = mapped_column(sa.Float)
    end_sec: Mapped[float] = mapped_column(sa.Float)
    metrics_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSONType, nullable=True)

    rehearsal: Mapped[Rehearsal] = relationship(back_populates="segments")


class HotSeat(Base):
    """Investor questions written by the coach. Each round of answers is a Rehearsal with this hot_seat_id."""

    __tablename__ = "hot_seats"

    id: Mapped[str] = mapped_column(sa.String(36), primary_key=True, default=new_id)
    profile_id: Mapped[str] = mapped_column(sa.String(36), sa.ForeignKey("profiles.id", ondelete="CASCADE"), index=True)
    title: Mapped[str] = mapped_column(sa.String(200))
    seconds: Mapped[int] = mapped_column(sa.Integer)  # per answer
    questions_json: Mapped[List[str]] = mapped_column(JSONType)
    source: Mapped[str] = mapped_column(sa.String(80))
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)


class Goal(Base):
    """A target for one metric, e.g. pace >= 70."""

    __tablename__ = "goals"

    id: Mapped[str] = mapped_column(sa.String(36), primary_key=True, default=new_id)
    profile_id: Mapped[str] = mapped_column(sa.String(36), sa.ForeignKey("profiles.id", ondelete="CASCADE"), index=True)
    metric: Mapped[str] = mapped_column(sa.String(40))
    op: Mapped[str] = mapped_column(sa.String(8))  # gte | lte | between
    target: Mapped[float] = mapped_column(sa.Float)
    target_max: Mapped[Optional[float]] = mapped_column(sa.Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "metric": self.metric,
            "op": self.op,
            "target": self.target,
            "target_max": self.target_max,
            "created_at": iso(self.created_at),
        }


class GameRun(Base):
    """One play of a training-arcade game."""

    __tablename__ = "game_runs"

    id: Mapped[str] = mapped_column(sa.String(36), primary_key=True, default=new_id)
    profile_id: Mapped[str] = mapped_column(sa.String(36), sa.ForeignKey("profiles.id", ondelete="CASCADE"), index=True)
    game: Mapped[str] = mapped_column(sa.String(32))
    difficulty: Mapped[str] = mapped_column(sa.String(16), default="medium")
    score: Mapped[float] = mapped_column(sa.Float)
    stats_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSONType, nullable=True)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "game": self.game,
            "difficulty": self.difficulty,
            "score": self.score,
            "stats": self.stats_json,
            "created_at": iso(self.created_at),
        }
