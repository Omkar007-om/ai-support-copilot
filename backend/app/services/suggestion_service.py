"""Suggestion service managing LLM reasoning, grounding validation, offline fallbacks, and human review."""

import logging
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import Suggestion, Ticket, TicketSource, utc_now
from app.llm.prompts import SYSTEM_PROMPT, build_user_prompt
from app.llm.providers import (
    LLMError,
    LLMRateLimitError,
    LLMUnavailableError,
    OpenAICompatibleClient,
)
from app.llm.validator import validate_and_filter_suggestion

logger = logging.getLogger(__name__)


def generate_offline_content(
    ticket: Ticket,
    sources: List[Dict[str, Any]],
    reason: str,
) -> Dict[str, Any]:
    """Generate deterministic, safe offline suggestion when LLM is unconfigured or unreachable."""
    top_source = sources[0] if sources else None
    steps: List[Dict[str, Any]] = []

    if top_source:
        steps.append({
            "text": f"Review standard runbook diagnostics in {top_source['document_title']}.",
            "sources": [top_source["source_id"]],
        })
        steps.append({
            "text": "Perform read-only diagnostic inspection as documented in the linked passage.",
            "sources": [top_source["source_id"]],
        })
    else:
        steps.append({
            "text": "Escalate ticket to on-call support team for manual review.",
            "sources": [],
        })

    return {
        "summary": f"Offline assistance for: {ticket.title}",
        "category_explanation": (
            f"Active model predicted {ticket.prediction.category if ticket.prediction else 'General'} "
            f"with reference to {top_source['document_title'] if top_source else 'manual queue'}."
        ),
        "steps": steps,
        "suggested_response": (
            "We have received your ticket and are currently reviewing the incident. "
            "Please stand by while our engineering team inspects system health."
        ),
        "evidence_sufficient": bool(top_source),
        "dropped_destructive_steps_count": 0,
        "dropped_invalid_citations_count": 0,
        "notice": f"Offline Mode: {reason}",
    }


def generate_insufficient_evidence_content(min_score: float) -> Dict[str, Any]:
    """Generate structured response when no knowledge base passage meets the relevance threshold."""
    return {
        "summary": "Insufficient knowledge base coverage.",
        "category_explanation": (
            f"No knowledge base runbooks exceeded the minimum similarity threshold ({min_score}). "
            "To prevent hallucinations, the AI did not generate speculative steps."
        ),
        "steps": [
            {
                "text": "Escalate inquiry to Tier 2 specialist queue for unmapped symptom.",
                "sources": [],
            }
        ],
        "suggested_response": (
            "We have logged your inquiry. Because this issue matches no standard troubleshooting runbook, "
            "it has been escalated for specialized manual analysis."
        ),
        "evidence_sufficient": False,
        "dropped_destructive_steps_count": 0,
        "dropped_invalid_citations_count": 0,
        "notice": f"Insufficient Evidence: No runbooks exceeded similarity threshold {min_score}. LLM call omitted.",
    }


def generate_ticket_suggestion(
    db: Session,
    ticket_id: int,
    client: Optional[OpenAICompatibleClient] = None,
) -> Suggestion:
    """Generate or regenerate an AI suggestion for a support ticket.

    STATE MACHINE & RESILIENCY:
    1. If the ticket already has an 'approved' or 'edited' suggestion, 409 Conflict is raised.
    2. If a 'pending' suggestion exists, it is marked 'superseded'.
    3. Threshold Gating: If no retrieved passages meet MIN_RETRIEVAL_SCORE, mode is 'insufficient_evidence'.
       The LLM is NOT called, eliminating cost and preventing hallucinations.
    4. Offline Fallback: If provider is 'none', rate limited, unavailable, or throws malformed JSON,
       mode falls back to 'offline' with 201 Created and clear notice.
    5. Ticket status becomes 'suggested' only when mode is 'llm'.
    """
    ticket = db.query(Ticket).filter(Ticket.id == ticket_id).first()
    if not ticket:
        raise ValueError(f"Ticket {ticket_id} not found.")

    # Check existing suggestions
    existing_suggestions = (
        db.query(Suggestion)
        .filter(Suggestion.ticket_id == ticket_id)
        .order_by(Suggestion.id.desc())
        .all()
    )

    for s in existing_suggestions:
        if s.status in ("approved", "edited"):
            raise ValueError(
                f"Cannot regenerate suggestion: Ticket {ticket_id} already has a decided suggestion (status: {s.status})."
            )
        if s.status == "pending":
            s.status = "superseded"

    # Retrieve attached ticket sources
    ticket_sources = (
        db.query(TicketSource)
        .filter(TicketSource.ticket_id == ticket_id)
        .order_by(TicketSource.rank)
        .all()
    )

    passages: List[Dict[str, Any]] = []
    allowed_source_ids = set()
    for ts in ticket_sources:
        allowed_source_ids.add(ts.source_id)
        passages.append({
            "source_id": ts.source_id,
            "document_title": ts.chunk.document.title if ts.chunk and ts.chunk.document else "Runbook",
            "score": ts.score,
            "excerpt": ts.chunk.text if ts.chunk else "",
        })

    # Filter passages meeting minimum score threshold
    threshold = settings.MIN_RETRIEVAL_SCORE
    qualifying_passages = [p for p in passages if p["score"] >= threshold]

    # Mode 1: Insufficient Evidence
    if not qualifying_passages:
        content = generate_insufficient_evidence_content(threshold)
        suggestion = Suggestion(
            ticket_id=ticket.id,
            mode="insufficient_evidence",
            status="pending",
            content=content,
            provider_model="none",
            latency_ms=0,
        )
        db.add(suggestion)
        db.commit()
        db.refresh(suggestion)
        return suggestion

    # Mode 2: Offline Mode (Provider disabled or unconfigured)
    if settings.LLM_PROVIDER == "none" or not client or not client.model:
        content = generate_offline_content(
            ticket=ticket,
            sources=qualifying_passages,
            reason="LLM provider disabled in settings (LLM_PROVIDER=none).",
        )
        suggestion = Suggestion(
            ticket_id=ticket.id,
            mode="offline",
            status="pending",
            content=content,
            provider_model="none",
            latency_ms=0,
        )
        db.add(suggestion)
        db.commit()
        db.refresh(suggestion)
        return suggestion

    # Mode 3: LLM Generation with Grounding Verification & Fallbacks
    user_prompt = build_user_prompt(
        ticket_title=ticket.title,
        ticket_description=ticket.description,
        ticket_error=ticket.error_message or "",
        predicted_category=ticket.prediction.category if ticket.prediction else "General",
        confidence=ticket.prediction.confidence if ticket.prediction else 0.5,
        passages=qualifying_passages,
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    try:
        response_dict = client.complete_chat(messages=messages)
        raw_content = response_dict["content"]
        latency_ms = response_dict.get("latency_ms", 0)

        # Grounding, citation reconciliation, and destructive filtering
        sanitized_content, dropped_destr, dropped_inv = validate_and_filter_suggestion(
            raw_response=raw_content,
            allowed_source_ids=allowed_source_ids,
        )

        suggestion = Suggestion(
            ticket_id=ticket.id,
            mode="llm",
            status="pending",
            content=sanitized_content,
            provider_model=response_dict.get("provider_model", client.model),
            latency_ms=latency_ms,
        )
        ticket.status = "suggested"
        db.add(suggestion)
        db.commit()
        db.refresh(suggestion)
        return suggestion

    except LLMRateLimitError as exc:
        logger.warning("LLM rate limit reached for ticket %d: %s", ticket.id, exc)
        content = generate_offline_content(
            ticket=ticket,
            sources=qualifying_passages,
            reason="LLM provider rate limit exceeded (HTTP 429 / hourly quota cap).",
        )
        suggestion = Suggestion(
            ticket_id=ticket.id,
            mode="offline",
            status="pending",
            content=content,
            provider_model=client.model,
            latency_ms=0,
        )
        db.add(suggestion)
        db.commit()
        db.refresh(suggestion)
        return suggestion

    except (LLMUnavailableError, Exception) as exc:
        logger.warning("LLM call failed for ticket %d: %s", ticket.id, type(exc).__name__)
        content = generate_offline_content(
            ticket=ticket,
            sources=qualifying_passages,
            reason=f"LLM provider error ({type(exc).__name__}). Showing verified runbook checklist.",
        )
        suggestion = Suggestion(
            ticket_id=ticket.id,
            mode="offline",
            status="pending",
            content=content,
            provider_model=client.model,
            latency_ms=0,
        )
        db.add(suggestion)
        db.commit()
        db.refresh(suggestion)
        return suggestion


def review_suggestion(
    db: Session,
    ticket_id: int,
    action: str,
    edited_response: Optional[str] = None,
    reviewer_note: Optional[str] = None,
) -> Suggestion:
    """Apply a human review decision to the pending suggestion.

    Actions:
        - 'approve': Accepts the generated suggestion as-is.
        - 'edit': Accepts the suggestion with human-edited response text (>= 10 chars).
        - 'reject': Discards the recommendation.

    Raises:
        ValueError: If suggestion does not exist, was already decided, or edit text is invalid.
    """
    suggestion = (
        db.query(Suggestion)
        .filter(Suggestion.ticket_id == ticket_id)
        .order_by(Suggestion.id.desc())
        .first()
    )

    if not suggestion:
        raise ValueError(f"No suggestion found for ticket {ticket_id}.")

    if suggestion.status in ("approved", "edited", "rejected"):
        raise ValueError(
            f"Suggestion was already decided with status '{suggestion.status}' and cannot be altered."
        )

    clean_action = action.lower().strip()
    if clean_action not in ("approve", "edit", "reject"):
        raise ValueError("Invalid review action. Allowed: 'approve', 'edit', 'reject'.")

    if clean_action == "edit":
        if not edited_response or len(edited_response.strip()) < 10:
            raise ValueError("Editing a suggestion requires an edited_response with at least 10 characters.")
        suggestion.status = "edited"
        suggestion.edited_response = edited_response.strip()
    elif clean_action == "approve":
        suggestion.status = "approved"
    elif clean_action == "reject":
        suggestion.status = "rejected"

    suggestion.reviewer_note = reviewer_note.strip() if reviewer_note else None
    suggestion.reviewed_at = utc_now()

    # Update ticket status to reviewed
    ticket = db.query(Ticket).filter(Ticket.id == ticket_id).first()
    if ticket:
        ticket.status = "reviewed"

    db.commit()
    db.refresh(suggestion)
    return suggestion
