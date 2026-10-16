"""SQLAlchemy ORM models for tickets, model predictions, documents, chunks, citations, and suggestions."""

from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    LargeBinary,
    String,
    Text,
    JSON,
)
from sqlalchemy.orm import relationship

from app.db.session import Base


def utc_now() -> datetime:
    """Return current timestamp in UTC timezone."""
    return datetime.now(timezone.utc)


class Ticket(Base):
    """Support ticket table storing user-reported inquiries.

    ARCHITECTURE NOTE:
    Tickets represent verified user submissions. Model classifications are stored
    separately in `predictions` because statistical inferences are probabilistic
    guesses, NOT verified facts.
    """

    __tablename__ = "tickets"

    id = Column(Integer, primary_key=True, index=True)
    title = Column(String(200), nullable=False)
    description = Column(Text, nullable=False)
    error_message = Column(Text, nullable=True)
    status = Column(String(50), nullable=False, default="new", index=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    # Relationship to probabilistic classification guess
    prediction = relationship(
        "Prediction",
        back_populates="ticket",
        uselist=False,
        cascade="all, delete-orphan",
    )

    # Relationship to retrieved knowledge base sources
    sources = relationship(
        "TicketSource",
        back_populates="ticket",
        cascade="all, delete-orphan",
        order_by="TicketSource.rank",
    )

    # Relationship to grounded copilot suggestions
    suggestions = relationship(
        "Suggestion",
        back_populates="ticket",
        cascade="all, delete-orphan",
        order_by="Suggestion.id.desc()",
    )

    # Relationship to verified human feedback
    feedback = relationship(
        "Feedback",
        back_populates="ticket",
        uselist=False,
        cascade="all, delete-orphan",
    )



class Prediction(Base):
    """Classification model prediction record.

    ARCHITECTURE / INTERVIEW NOTE:
    Model predictions are probabilistic inferences produced by a statistical classifier.
    They must never be conflated with ground truth or verified human feedback.
    """

    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    ticket_id = Column(
        Integer,
        ForeignKey("tickets.id", ondelete="CASCADE"),
        unique=True,
        nullable=False,
        index=True,
    )
    category = Column(String(100), nullable=False, index=True)
    confidence = Column(Float, nullable=False)
    top3 = Column(JSON, nullable=False)
    model_version = Column(String(50), nullable=False)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    ticket = relationship("Ticket", back_populates="prediction")


class Document(Base):
    """Knowledge base document record."""

    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    source_id = Column(String(50), unique=True, nullable=False, index=True)  # e.g. KB-0001
    title = Column(String(255), unique=True, nullable=False, index=True)
    filename = Column(String(255), nullable=False)
    embedding_model = Column(String(100), nullable=False, index=True)
    n_chunks = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    chunks = relationship(
        "Chunk",
        back_populates="document",
        cascade="all, delete-orphan",
        order_by="Chunk.chunk_index",
    )


class Chunk(Base):
    """Knowledge base chunk with binary float32 vector embedding."""

    __tablename__ = "chunks"

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(
        Integer,
        ForeignKey("documents.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    chunk_index = Column(Integer, nullable=False)
    source_id = Column(String(50), nullable=False, index=True)  # e.g. KB-0001#1
    text = Column(Text, nullable=False)
    embedding = Column(LargeBinary, nullable=False)  # float32 array as raw bytes
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    document = relationship("Document", back_populates="chunks")


class TicketSource(Base):
    """Retrieved knowledge base source attached to a ticket."""

    __tablename__ = "ticket_sources"

    id = Column(Integer, primary_key=True, index=True)
    ticket_id = Column(
        Integer,
        ForeignKey("tickets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    chunk_id = Column(
        Integer,
        ForeignKey("chunks.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    source_id = Column(String(50), nullable=False)  # e.g. KB-0001#2
    rank = Column(Integer, nullable=False)          # 1 to 5
    score = Column(Float, nullable=False)           # Cosine similarity score
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)

    ticket = relationship("Ticket", back_populates="sources")
    chunk = relationship("Chunk")


class Suggestion(Base):
    """Grounded AI resolution suggestion record subject to mandatory human review.

    HUMAN-IN-THE-LOOP SAFETY NOTE:
    Every suggestion is created in 'pending' status. AI suggestions are never
    executed automatically. Human decision (approve, edit, or reject) is mandatory.
    """

    __tablename__ = "suggestions"

    id = Column(Integer, primary_key=True, index=True)
    ticket_id = Column(
        Integer,
        ForeignKey("tickets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    mode = Column(String(50), nullable=False)  # "llm", "offline", "insufficient_evidence"
    status = Column(String(50), nullable=False, default="pending", index=True)  # "pending", "approved", "edited", "rejected", "superseded"
    content = Column(JSON, nullable=False)  # summary, category_explanation, steps, suggested_response, evidence_sufficient
    edited_response = Column(Text, nullable=True)
    reviewer_note = Column(Text, nullable=True)
    provider_model = Column(String(100), nullable=True)
    latency_ms = Column(Integer, nullable=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    ticket = relationship("Ticket", back_populates="suggestions")


class Feedback(Base):
    """Verified ground-truth category feedback provided by a human operator.

    DATA FLYWHEEL / ACTIVE RETRAINING ARCHITECTURE:
    - `predicted_category` and `corrected_category` are stored SEPARATELY.
      This preserves empirical auditability of model classification error rates.
    - `is_correct`: True if predicted == corrected.
    - `trainable`: Flag indicating whether this human-verified record is approved
      for incorporation into subsequent supervised model retraining cycles (Phase 8).
    - Upsert semantics: Exactly one verified feedback record exists per ticket.
    """

    __tablename__ = "feedback"

    id = Column(Integer, primary_key=True, index=True)
    ticket_id = Column(
        Integer,
        ForeignKey("tickets.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    predicted_category = Column(String(100), nullable=False)
    corrected_category = Column(String(100), nullable=False)
    is_correct = Column(Boolean, nullable=False)
    note = Column(Text, nullable=True)
    trainable = Column(Boolean, nullable=False, default=True)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)
    ticket = relationship("Ticket", back_populates="feedback")


class ModelVersion(Base):
    """Lifecycle tracking and governance record for model versions.

    MLOPS & GOVERNANCE ARCHITECTURE:
    - version: Semantic identifier (e.g. "v1", "v2").
    - status: 'active', 'archived', 'rejected', 'rolled_back'.
    - n_train, n_feedback, n_test: Sample size provenance.
    - metrics: Snapshot of test set evaluation metrics at decision time.
    - decision_reason: Human-readable rationale for promotion, rejection, or rollback.
    """

    __tablename__ = "model_versions"

    id = Column(Integer, primary_key=True, index=True)
    version = Column(String(50), nullable=False, unique=True, index=True)
    status = Column(String(50), nullable=False, default="active", index=True)
    trained_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)
    n_train = Column(Integer, nullable=False)
    n_feedback = Column(Integer, nullable=False, default=0)
    n_test = Column(Integer, nullable=False)
    metrics = Column(JSON, nullable=False)
    decision_reason = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), default=utc_now, nullable=False)


