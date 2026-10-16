import json
import os
from datetime import datetime
from typing import List, Optional
from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.api.deps import get_classifier, get_db, get_embedder, get_llm_client, verify_api_key
from app.api.schemas import (
    CategoryCount,
    DocumentResponse,
    FeedbackCreate,
    FeedbackResponse,
    ModelDetailsResponse,
    ModelVersionResponse,
    PredictionResponse,
    SearchResultResponse,
    SourceResponse,
    StatsResponse,
    SuggestionResponse,
    SuggestionReviewRequest,
    TicketCreate,
    TicketListResponse,
    TicketResponse,
)
from app.core.config import settings
from app.db.models import Document, Feedback, ModelVersion, Prediction, Suggestion, Ticket, utc_now
from app.llm.providers import OpenAICompatibleClient
from app.ml.inference import TicketClassifier
from app.retrieval.embedder import BaseEmbedder, EmbeddingUnavailable
from app.retrieval.ingest import (
    DuplicateDocumentTitleError,
    InvalidDocumentError,
    ingest_document,
)
from app.retrieval.search import search_kb
from app.services import suggestion_service, ticket_service

router = APIRouter(prefix="/api", tags=["copilot"])


def format_ticket_response(ticket: Ticket) -> TicketResponse:
    """Format ORM Ticket model into TicketResponse with joined prediction, sources, suggestion, and feedback."""
    sources: List[SourceResponse] = []
    if ticket.sources:
        for s in ticket.sources:
            sources.append(
                SourceResponse(
                    source_id=s.source_id,
                    rank=s.rank,
                    score=s.score,
                    excerpt=s.chunk.text if s.chunk else None,
                    document_title=s.chunk.document.title if s.chunk and s.chunk.document else None,
                )
            )

    latest_suggestion = None
    if ticket.suggestions:
        # Find latest active suggestion that is not superseded
        for sug in ticket.suggestions:
            if sug.status != "superseded":
                latest_suggestion = SuggestionResponse.model_validate(sug)
                break

    return TicketResponse(
        id=ticket.id,
        title=ticket.title,
        description=ticket.description,
        error_message=ticket.error_message,
        status=ticket.status,
        created_at=ticket.created_at,
        prediction=PredictionResponse.model_validate(ticket.prediction) if ticket.prediction else None,
        sources=sources,
        suggestion=latest_suggestion,
        feedback=FeedbackResponse.model_validate(ticket.feedback) if ticket.feedback else None,
    )



# ------------------------------------------------------------------------------
# System & Health
# ------------------------------------------------------------------------------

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


# ------------------------------------------------------------------------------
# Support Tickets
# ------------------------------------------------------------------------------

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
    embedder: BaseEmbedder = Depends(get_embedder),
):
    """Submit a new support ticket.

    1. Ticket is guaranteed to be saved first.
    2. ML model predicts category with calibrated confidence.
    3. Top 5 relevant knowledge base passages are retrieved and linked.
    """
    ticket = ticket_service.create_ticket(
        db=db,
        ticket_in=ticket_in,
        classifier=classifier,
        embedder=embedder,
    )
    refreshed = ticket_service.get_ticket(db=db, ticket_id=ticket.id)
    return format_ticket_response(refreshed or ticket)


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
    formatted = [format_ticket_response(t) for t in items]
    return TicketListResponse(
        items=formatted,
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
    """Retrieve details, model prediction, and retrieved sources for a single ticket by ID."""
    ticket = ticket_service.get_ticket(db=db, ticket_id=ticket_id)
    if not ticket:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Ticket with id {ticket_id} not found.",
        )
    return format_ticket_response(ticket)


# ------------------------------------------------------------------------------
# Grounded Suggestions & Human-in-the-Loop Review
# ------------------------------------------------------------------------------

@router.post(
    "/tickets/{ticket_id}/suggestion",
    response_model=SuggestionResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(verify_api_key)],
)
def generate_suggestion_endpoint(
    ticket_id: int,
    db: Session = Depends(get_db),
    llm_client: Optional[OpenAICompatibleClient] = Depends(get_llm_client),
):
    """Generate or regenerate an AI suggestion for a ticket.

    Returns 409 Conflict if the suggestion was already approved or edited by a human.
    """
    try:
        suggestion = suggestion_service.generate_ticket_suggestion(
            db=db,
            ticket_id=ticket_id,
            client=llm_client,
        )
        return suggestion
    except ValueError as exc:
        msg = str(exc)
        if "already has a decided suggestion" in msg:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=msg)
        if "not found" in msg.lower():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=msg)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=msg)


@router.post(
    "/tickets/{ticket_id}/suggestion/review",
    response_model=SuggestionResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(verify_api_key)],
)
def review_suggestion_endpoint(
    ticket_id: int,
    review_in: SuggestionReviewRequest,
    db: Session = Depends(get_db),
):
    """Apply a human review decision (approve, edit, reject) to a pending suggestion.

    Returns 409 Conflict if already decided.
    """
    try:
        suggestion = suggestion_service.review_suggestion(
            db=db,
            ticket_id=ticket_id,
            action=review_in.action,
            edited_response=review_in.edited_response,
            reviewer_note=review_in.reviewer_note,
        )
        return suggestion
    except ValueError as exc:
        msg = str(exc)
        if "already decided" in msg:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=msg)
        if "not found" in msg.lower():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=msg)
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=msg)


# ------------------------------------------------------------------------------
# Knowledge Base (KB) Management & Semantic Search
# ------------------------------------------------------------------------------

@router.post(
    "/kb/documents",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(verify_api_key)],
)
async def upload_document_endpoint(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    embedder: BaseEmbedder = Depends(get_embedder),
):
    """Upload and ingest a troubleshooting document (.txt, .md, .pdf) into the knowledge base."""
    filename = file.filename or "unknown.txt"
    try:
        content_bytes = await file.read()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not read uploaded file: {exc}",
        )

    try:
        doc = ingest_document(
            db=db,
            filename=filename,
            content_bytes=content_bytes,
            embedder=embedder,
        )
        return doc
    except DuplicateDocumentTitleError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        )
    except InvalidDocumentError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )
    except EmbeddingUnavailable as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Embedding service currently unavailable: {exc}",
        )


@router.get(
    "/kb/documents",
    response_model=List[DocumentResponse],
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(verify_api_key)],
)
def list_documents_endpoint(
    db: Session = Depends(get_db),
):
    """List all ingested documents in the knowledge base."""
    docs = db.query(Document).order_by(Document.id.desc()).all()
    return docs


@router.get(
    "/kb/search",
    response_model=List[SearchResultResponse],
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(verify_api_key)],
)
def search_kb_endpoint(
    q: str = Query(..., min_length=1, description="Semantic search query"),
    k: int = Query(5, ge=1, le=20, description="Number of results to retrieve"),
    db: Session = Depends(get_db),
    embedder: BaseEmbedder = Depends(get_embedder),
):
    """Execute semantic top-k vector search over knowledge base chunks."""
    try:
        results = search_kb(db=db, query=q, k=k, embedder=embedder)
        return results
    except EmbeddingUnavailable as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Embedding service currently unavailable: {exc}",
        )


# ------------------------------------------------------------------------------
# Dashboard Statistics & Model Information (Phase 6)
# ------------------------------------------------------------------------------

@router.get(
    "/stats",
    response_model=StatsResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(verify_api_key)],
)
def get_stats_endpoint(
    db: Session = Depends(get_db),
    classifier: Optional[TicketClassifier] = Depends(get_classifier),
):
    """Retrieve operational statistics: counts, awaiting review count, and category distribution."""
    total_tickets = db.query(Ticket).count()
    awaiting_review = db.query(Suggestion).filter(Suggestion.status == "pending").count()
    active_model_version = classifier.version if classifier else None

    # Standard 6 synthetic categories
    standard_categories = [
        "Access and Authentication",
        "Application Errors",
        "Database",
        "Network",
        "Performance Issues",
        "Server and Infrastructure",
    ]
    counts_map = {cat: 0 for cat in standard_categories}

    # Query real ticket prediction distribution
    results = (
        db.query(Prediction.category, func.count(Prediction.ticket_id))
        .group_by(Prediction.category)
        .all()
    )
    for cat, count in results:
        if cat:
            counts_map[cat] = count

    category_distribution = [
        CategoryCount(category=cat, count=cnt)
        for cat, cnt in counts_map.items()
    ]

    return StatsResponse(
        total_tickets=total_tickets,
        awaiting_review=awaiting_review,
        active_model_version=active_model_version,
        category_distribution=category_distribution,
    )


@router.get(
    "/model",
    response_model=ModelDetailsResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(verify_api_key)],
)
def get_model_endpoint(
    classifier: Optional[TicketClassifier] = Depends(get_classifier),
):
    """Read metadata.json and metrics.json from models/active directory."""
    backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    active_dir = os.path.join(backend_dir, "models", "active")
    metadata_path = os.path.join(active_dir, "metadata.json")
    metrics_path = os.path.join(active_dir, "metrics.json")

    metadata = None
    metrics = None

    if os.path.exists(metadata_path):
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
        except Exception:
            metadata = None

    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, "r", encoding="utf-8") as f:
                metrics = json.load(f)
        except Exception:
            metrics = None

    status_str = "loaded" if (classifier and metadata) else "not_loaded"
    version_str = classifier.version if classifier else (metadata.get("version") if metadata else None)

    return ModelDetailsResponse(
        status=status_str,
        version=version_str,
        metadata=metadata,
        metrics=metrics,
    )


# ------------------------------------------------------------------------------
# Verified Human Feedback (Phase 7)
# ------------------------------------------------------------------------------

@router.get(
    "/categories",
    response_model=List[str],
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(verify_api_key)],
)
def get_categories_endpoint(
    classifier: Optional[TicketClassifier] = Depends(get_classifier),
):
    """Return recognized category classes from the active model pipeline."""
    if classifier and hasattr(classifier, "classes_") and classifier.classes_:
        return list(classifier.classes_)
    if classifier and classifier.pipeline is not None and hasattr(classifier.pipeline, "classes_"):
        return list(classifier.pipeline.classes_)

    return [
        "Access and Authentication",
        "Application Errors",
        "Database",
        "Network",
        "Performance Issues",
        "Server and Infrastructure",
    ]


@router.post(
    "/tickets/{ticket_id}/feedback",
    response_model=FeedbackResponse,
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(verify_api_key)],
)
def submit_ticket_feedback_endpoint(
    ticket_id: int,
    feedback_in: FeedbackCreate,
    db: Session = Depends(get_db),
    classifier: Optional[TicketClassifier] = Depends(get_classifier),
):
    """Submit or update verified ground truth category feedback for a ticket (upsert)."""
    ticket = db.query(Ticket).filter(Ticket.id == ticket_id).first()
    if not ticket:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Ticket #{ticket_id} not found.",
        )

    # Determine recognized categories
    if classifier and hasattr(classifier, "classes_") and classifier.classes_:
        valid_categories = list(classifier.classes_)
    elif classifier and classifier.pipeline is not None and hasattr(classifier.pipeline, "classes_"):
        valid_categories = list(classifier.pipeline.classes_)
    else:
        valid_categories = [
            "Access and Authentication",
            "Application Errors",
            "Database",
            "Network",
            "Performance Issues",
            "Server and Infrastructure",
        ]

    if feedback_in.corrected_category not in valid_categories:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unknown category '{feedback_in.corrected_category}'. "
                f"Must be one of: {valid_categories}"
            ),
        )

    # Snapshot predicted category from ticket prediction (or fallback if unclassified)
    predicted_cat = (
        ticket.prediction.category
        if ticket.prediction and ticket.prediction.category
        else "Unclassified"
    )

    # Determine is_correct
    is_correct = (
        feedback_in.is_correct
        if feedback_in.is_correct is not None
        else (feedback_in.corrected_category == predicted_cat)
    )

    # Upsert feedback
    now = utc_now()
    existing_feedback = db.query(Feedback).filter(Feedback.ticket_id == ticket_id).first()
    if existing_feedback:
        existing_feedback.predicted_category = predicted_cat
        existing_feedback.corrected_category = feedback_in.corrected_category
        existing_feedback.is_correct = is_correct
        existing_feedback.note = feedback_in.note
        existing_feedback.trainable = feedback_in.trainable
        existing_feedback.updated_at = now
        feedback_obj = existing_feedback
    else:
        feedback_obj = Feedback(
            ticket_id=ticket_id,
            predicted_category=predicted_cat,
            corrected_category=feedback_in.corrected_category,
            is_correct=is_correct,
            note=feedback_in.note,
            trainable=feedback_in.trainable,
            created_at=now,
            updated_at=now,
        )
        db.add(feedback_obj)

    db.commit()
    db.refresh(feedback_obj)
    return feedback_obj


# ------------------------------------------------------------------------------
# Controlled Retraining & Model Versions (Phase 8)
# ------------------------------------------------------------------------------

@router.get(
    "/model/versions",
    response_model=List[ModelVersionResponse],
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(verify_api_key)],
)
def get_model_versions_endpoint(
    db: Session = Depends(get_db),
    classifier: Optional[TicketClassifier] = Depends(get_classifier),
):
    """Retrieve model versions history, status, provenance, and promotion decisions."""
    versions = db.query(ModelVersion).order_by(ModelVersion.id.desc()).all()
    if not versions:
        # Auto-seed initial active baseline v1 model if available on disk
        backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        active_dir = os.path.join(backend_dir, "models", "active")
        meta_path = os.path.join(active_dir, "metadata.json")
        metrics_path = os.path.join(active_dir, "metrics.json")
        if os.path.exists(meta_path) and os.path.exists(metrics_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                with open(metrics_path, "r", encoding="utf-8") as f:
                    metrics = json.load(f)

                trained_at_str = meta.get("trained_at")
                trained_at_dt = (
                    datetime.fromisoformat(trained_at_str)
                    if trained_at_str
                    else utc_now()
                )

                v1 = ModelVersion(
                    version=meta.get("version", "v1"),
                    status="active",
                    trained_at=trained_at_dt,
                    n_train=meta.get("n_train", 1328),
                    n_feedback=meta.get("n_feedback", 0),
                    n_test=meta.get("n_test", 360),
                    metrics=metrics.get("active_model", {}),
                    decision_reason="Initial baseline model trained on synthetic compositional dataset.",
                )
                db.add(v1)
                db.commit()
                db.refresh(v1)
                versions = [v1]
            except Exception:
                pass

    return versions



