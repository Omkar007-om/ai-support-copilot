"""Ticket lifecycle management service ensuring resilient storage, decoupled classification, and RAG retrieval."""

import logging
from typing import List, Optional, Tuple
from sqlalchemy import or_, func
from sqlalchemy.orm import Session, joinedload

from app.api.schemas import TicketCreate
from app.db.models import Prediction, Ticket, TicketSource
from app.ml.inference import TicketClassifier
from app.ml.text import build_ticket_text
from app.retrieval.embedder import BaseEmbedder
from app.retrieval.search import search_kb

logger = logging.getLogger(__name__)


def create_ticket(
    db: Session,
    ticket_in: TicketCreate,
    classifier: Optional[TicketClassifier] = None,
    embedder: Optional[BaseEmbedder] = None,
) -> Ticket:
    """Store ticket first, then attempt probabilistic ML classification and knowledge base retrieval.

    CRITICAL ARCHITECTURAL RESILIENCY:
    1. The ticket is committed to the database FIRST with status 'new'.
    2. If the ML model fails, the ticket remains safely persisted with status 'new'.
    3. If the embedder fails or the KB is empty, retrieval errors are logged safely and
       the ticket is never discarded.

    PRIVACY:
    Never log ticket text or error messages containing user text.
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

    # 1. Attempt ML classification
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
            logger.warning(
                "Classification skipped for ticket id=%d due to inference error: %s",
                ticket.id,
                type(exc).__name__,
            )
            db.rollback()

    # 2. Attempt RAG retrieval for top 5 relevant knowledge base passages
    if embedder is not None:
        try:
            query_text = build_ticket_text(ticket.title, ticket.description, ticket.error_message)
            top_sources = search_kb(db=db, query=query_text, k=5, embedder=embedder)

            for rank_idx, s in enumerate(top_sources, start=1):
                ts = TicketSource(
                    ticket_id=ticket.id,
                    chunk_id=s["chunk_id"],
                    source_id=s["source_id"],
                    rank=rank_idx,
                    score=s["score"],
                )
                db.add(ts)

            if top_sources:
                db.commit()
                db.refresh(ticket)
        except Exception as exc:
            logger.warning(
                "KB retrieval skipped for ticket id=%d due to search error: %s",
                ticket.id,
                type(exc).__name__,
            )
            db.rollback()

    return ticket


def get_ticket(db: Session, ticket_id: int) -> Optional[Ticket]:
    """Retrieve a single ticket by its primary key with prediction and retrieved sources attached."""
    return (
        db.query(Ticket)
        .options(
            joinedload(Ticket.prediction),
            joinedload(Ticket.sources).joinedload(TicketSource.chunk),
        )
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
    """Search and filter tickets with pagination."""
    query = db.query(Ticket).options(
        joinedload(Ticket.prediction),
        joinedload(Ticket.sources),
    )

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
