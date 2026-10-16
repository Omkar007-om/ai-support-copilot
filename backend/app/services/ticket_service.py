"""Ticket lifecycle management service ensuring resilient storage and decoupled classification."""

import logging
from typing import List, Optional, Tuple
from sqlalchemy import or_, func
from sqlalchemy.orm import Session, joinedload

from app.api.schemas import TicketCreate
from app.db.models import Prediction, Ticket
from app.ml.inference import TicketClassifier

logger = logging.getLogger(__name__)


def create_ticket(
    db: Session,
    ticket_in: TicketCreate,
    classifier: Optional[TicketClassifier] = None,
) -> Ticket:
    """Store ticket first, then attempt probabilistic ML classification.

    CRITICAL ARCHITECTURAL RESILIENCY:
    The ticket is committed to the database FIRST with status 'new'.
    If the ML model is missing, throws an exception, or encounters corrupted input,
    the ticket is NEVER lost or discarded. It remains safely persisted with status 'new'.

    PRIVACY / COMPLIANCE:
    Ticket titles, descriptions, and error messages are untrusted end-user data.
    Never log ticket text to standard loggers or error reports.
    """
    ticket = Ticket(
        title=ticket_in.title,
        description=ticket_in.description,
        error_message=ticket_in.error_message,
        status="new",
    )
    db.add(ticket)
    db.commit()
    db.refresh(ticket)

    # Attempt inference only after the ticket is securely committed
    if classifier is not None:
        try:
            pred_data = classifier.predict(
                title=ticket.title,
                description=ticket.description,
                error_message=ticket.error_message,
            )

            prediction = Prediction(
                ticket_id=ticket.id,
                category=pred_data["category"],
                confidence=pred_data["confidence"],
                top3=pred_data["top3"],
                model_version=pred_data["model_version"],
            )
            db.add(prediction)
            ticket.status = "classified"
            db.commit()
            db.refresh(ticket)
        except Exception as exc:
            # Safe logging: record ticket ID and exception class name only; NEVER user text
            logger.warning(
                "Classification skipped for ticket id=%d due to inference error: %s",
                ticket.id,
                type(exc).__name__,
            )
            db.rollback()
            # Ticket status remains 'new'

    return ticket


def get_ticket(db: Session, ticket_id: int) -> Optional[Ticket]:
    """Retrieve a single ticket by its primary key with prediction attached."""
    return (
        db.query(Ticket)
        .options(joinedload(Ticket.prediction))
        .filter(Ticket.id == ticket_id)
        .first()
    )


def list_tickets(
    db: Session,
    q: Optional[str] = None,
    category: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
) -> Tuple[List[Ticket], int]:
    """Search and filter tickets with pagination.

    Args:
        db: Active database session.
        q: Optional search query matching title, description, or error message.
        category: Optional filter for predicted category.
        limit: Maximum records to return (default: 50).
        offset: Offset for pagination.

    Returns:
        Tuple of (list of matching tickets, total count matching filter).
    """
    query = db.query(Ticket).options(joinedload(Ticket.prediction))

    if category:
        query = query.join(Ticket.prediction).filter(Prediction.category == category)

    if q and q.strip():
        search_pattern = f"%{q.strip()}%"
        query = query.filter(
            or_(
                Ticket.title.ilike(search_pattern),
                Ticket.description.ilike(search_pattern),
                Ticket.error_message.ilike(search_pattern),
            )
        )

    total_count = query.with_entities(func.count(Ticket.id)).scalar() or 0

    items = (
        query.order_by(Ticket.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    return items, total_count
