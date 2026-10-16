"""API route definitions for health checks and ticket management."""

from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.api.deps import get_classifier, get_db, verify_api_key
from app.api.schemas import TicketCreate, TicketListResponse, TicketResponse
from app.core.config import settings
from app.ml.inference import TicketClassifier
from app.services import ticket_service

router = APIRouter(prefix="/api", tags=["tickets"])


@router.get("/health", status_code=status.HTTP_200_OK)
def health_check(
    classifier: Optional[TicketClassifier] = Depends(get_classifier),
):
    """Health check endpoint exposing system status and active model status."""
    return {
        "status": "ok",
        "environment": settings.ENVIRONMENT,
        "model_loaded": classifier is not None,
        "model_version": classifier.version if classifier else None,
    }


@router.post(
    "/tickets",
    response_model=TicketResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(verify_api_key)],
)
def create_ticket_endpoint(
    ticket_in: TicketCreate,
    db: Session = Depends(get_db),
    classifier: Optional[TicketClassifier] = Depends(get_classifier),
):
    """Submit a new support ticket.

    The ticket is guaranteed to be saved first. If the ML classifier is active,
    a probabilistic prediction guess will be computed and attached.
    """
    ticket = ticket_service.create_ticket(db=db, ticket_in=ticket_in, classifier=classifier)
    return ticket


@router.get(
    "/tickets",
    response_model=TicketListResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(verify_api_key)],
)
def list_tickets_endpoint(
    q: Optional[str] = Query(None, description="Search term for title, description, or error log"),
    category: Optional[str] = Query(None, description="Filter by predicted category"),
    limit: int = Query(50, ge=1, le=200, description="Page size limit"),
    offset: int = Query(0, ge=0, description="Offset for pagination"),
    db: Session = Depends(get_db),
):
    """Retrieve a paginated list of tickets with optional text search and category filter."""
    items, total = ticket_service.list_tickets(
        db=db,
        q=q,
        category=category,
        limit=limit,
        offset=offset,
    )
    return TicketListResponse(
        items=items,
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/tickets/{ticket_id}",
    response_model=TicketResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(verify_api_key)],
)
def get_ticket_endpoint(
    ticket_id: int,
    db: Session = Depends(get_db),
):
    """Retrieve details and prediction for a single ticket by ID."""
    ticket = ticket_service.get_ticket(db=db, ticket_id=ticket_id)
    if not ticket:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Ticket with id {ticket_id} not found.",
        )
    return ticket
