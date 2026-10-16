"""SQLAlchemy ORM models for tickets, model predictions, and copilot entities."""

from datetime import datetime, timezone
from sqlalchemy import (
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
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
