"""Tests for Phase 5 Grounded LLM Suggestion Engine and Human Review.

NOTE: All tests use httpx.MockTransport and fake responses.
NEVER makes real LLM network calls.
"""

import json
from typing import Generator
import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.deps import get_classifier, get_db, get_embedder, get_llm_client
from app.core.config import settings
from app.db.models import Base, Document, Ticket, TicketSource
from app.llm.providers import (
    HourlyCallLimiter,
    LLMRateLimitError,
    LLMUnavailableError,
    OpenAICompatibleClient,
    call_limiter,
    sanitize_secrets,
)
from app.llm.validator import validate_and_filter_suggestion
from app.main import app
from app.retrieval.embedder import HashingEmbedder
from app.retrieval.ingest import ingest_document

from tests.conftest import TestingSessionLocal


@pytest.fixture
def seeded_ticket_and_kb():
    """Create a test ticket with linked knowledge base passages in the test database."""
    db = TestingSessionLocal()
    embedder = HashingEmbedder()

    # Ingest document
    doc = ingest_document(
        db=db,
        filename="db_runbook.md",
        content_bytes=b"# KB-0001: Postgres Deadlocks\n\n1. Inspect pg_stat_activity.\n2. Check query lock contention.",
        embedder=embedder,
    )

    # Create ticket
    ticket = Ticket(
        title="PostgreSQL deadlock on checkout",
        description="Transactions failing with deadlock detected error in billing table.",
        error_message="psycopg2.OperationalError: deadlock detected",
        status="classified",
    )
    db.add(ticket)
    db.commit()
    db.refresh(ticket)

    # Link source with high score (0.85)
    source = TicketSource(
        ticket_id=ticket.id,
        chunk_id=doc.chunks[0].id,
        source_id="KB-0001#1",
        rank=1,
        score=0.85,
    )
    db.add(source)
    db.commit()
    ticket_id = ticket.id
    db.close()
    return ticket_id


def test_offline_mode_when_provider_is_none(client, seeded_ticket_and_kb):
    """Verify that when LLM_PROVIDER is 'none', offline checklist is generated."""
    original_provider = settings.LLM_PROVIDER
    try:
        settings.LLM_PROVIDER = "none"
        app.dependency_overrides[get_llm_client] = lambda: None

        resp = client.post(f"/api/tickets/{seeded_ticket_and_kb}/suggestion")
        assert resp.status_code == 201
        data = resp.json()
        assert data["mode"] == "offline"
        assert data["status"] == "pending"
        assert "Offline Mode" in data["content"]["notice"]
        assert len(data["content"]["steps"]) > 0
    finally:
        settings.LLM_PROVIDER = original_provider


def test_validator_preserves_valid_and_drops_invented_citations():
    """Verify that validator keeps valid citations and drops hallucinated IDs."""
    allowed_ids = {"KB-0001#1", "KB-0001#2"}
    mock_llm_json = json.dumps({
        "summary": "Postgres deadlock issue",
        "category_explanation": "Explained in runbook.",
        "steps": [
            {"text": "Inspect pg_stat_activity.", "sources": ["KB-0001#1"]},
            {"text": "Check hallucinated runbook.", "sources": ["KB-9999#1"]},  # Invalid
        ],
        "suggested_response": "Please check database locks.",
        "evidence_sufficient": True,
    })

    sanitized, dropped_destr, dropped_inv = validate_and_filter_suggestion(
        raw_response=mock_llm_json,
        allowed_source_ids=allowed_ids,
    )

    assert dropped_destr == 0
    assert dropped_inv == 1
    # Step 2 had no valid citations remaining, so only step 1 should remain
    assert len(sanitized["steps"]) == 1
    assert sanitized["steps"][0]["sources"] == ["KB-0001#1"]


def test_validator_drops_destructive_commands():
    """Verify that steps with destructive commands like DROP TABLE or rm -rf are stripped."""
    allowed_ids = {"KB-0001#1"}
    mock_llm_json = json.dumps({
        "summary": "Postgres deadlock issue",
        "category_explanation": "Testing safety denylist.",
        "steps": [
            {"text": "Run DROP TABLE orders; to clear deadlocks.", "sources": ["KB-0001#1"]},
            {"text": "Execute rm -rf /var/log/postgresql to free disk.", "sources": ["KB-0001#1"]},
            {"text": "Inspect active query sessions safely.", "sources": ["KB-0001#1"]},
        ],
        "suggested_response": "Safe response.",
        "evidence_sufficient": True,
    })

    sanitized, dropped_destr, dropped_inv = validate_and_filter_suggestion(
        raw_response=mock_llm_json,
        allowed_source_ids=allowed_ids,
    )

    assert dropped_destr == 2
    assert sanitized["dropped_destructive_steps_count"] == 2
    assert len(sanitized["steps"]) == 1
    assert "Inspect active query" in sanitized["steps"][0]["text"]


def test_insufficient_evidence_bypasses_llm(client):
    """Verify that when no passages meet MIN_RETRIEVAL_SCORE, LLM is never called."""
    db = TestingSessionLocal()
    # Ticket with no sources
    ticket = Ticket(
        title="Unrelated obscure problem",
        description="Nothing in knowledge base matches this exotic inquiry.",
        status="new",
    )
    db.add(ticket)
    db.commit()
    t_id = ticket.id
    db.close()

    llm_called = False

    def fake_handler(request: httpx.Request):
        nonlocal llm_called
        llm_called = True
        return httpx.Response(200, json={})

    mock_client = OpenAICompatibleClient(
        base_url="https://fake.llm/v1",
        api_key="fake-key",
        model="fake-model",
        transport=httpx.MockTransport(fake_handler),
    )
    app.dependency_overrides[get_llm_client] = lambda: mock_client

    try:
        resp = client.post(f"/api/tickets/{t_id}/suggestion")
        assert resp.status_code == 201
        data = resp.json()
        assert data["mode"] == "insufficient_evidence"
        assert data["content"]["evidence_sufficient"] is False
        assert llm_called is False  # LLM call was bypassed!
    finally:
        app.dependency_overrides.pop(get_llm_client, None)


def test_llm_rate_limit_falls_back_to_offline(client, seeded_ticket_and_kb):
    """Verify that HTTP 429 from provider falls back to offline mode with 201 Created."""
    def rate_limit_handler(request: httpx.Request):
        return httpx.Response(429, json={"error": "Rate limit exceeded"})

    mock_client = OpenAICompatibleClient(
        base_url="https://fake.llm/v1",
        api_key="fake-key",
        model="fake-model",
        transport=httpx.MockTransport(rate_limit_handler),
    )
    original_provider = settings.LLM_PROVIDER
    try:
        settings.LLM_PROVIDER = "openai_compatible"
        app.dependency_overrides[get_llm_client] = lambda: mock_client

        resp = client.post(f"/api/tickets/{seeded_ticket_and_kb}/suggestion")
        assert resp.status_code == 201
        data = resp.json()
        assert data["mode"] == "offline"
        assert "rate limit" in data["content"]["notice"].lower()
    finally:
        settings.LLM_PROVIDER = original_provider
        app.dependency_overrides.pop(get_llm_client, None)


def test_hourly_call_cap_enforced(client, seeded_ticket_and_kb):
    """Verify sliding-window call cap falls back to offline mode when budget exceeded."""
    limiter = HourlyCallLimiter(max_calls_per_hour=2)

    # Exhaust budget
    assert limiter.allow_call() is True
    assert limiter.allow_call() is True
    assert limiter.allow_call() is False

    mock_client = OpenAICompatibleClient(
        base_url="https://fake.llm/v1",
        api_key="fake-key",
        model="fake-model",
    )
    import app.llm.providers as llm_providers
    llm_providers.call_limiter = limiter

    original_provider = settings.LLM_PROVIDER
    try:
        settings.LLM_PROVIDER = "openai_compatible"
        app.dependency_overrides[get_llm_client] = lambda: mock_client

        resp = client.post(f"/api/tickets/{seeded_ticket_and_kb}/suggestion")
        assert resp.status_code == 201
        data = resp.json()
        assert data["mode"] == "offline"
        assert "hourly quota cap" in data["content"]["notice"].lower()
    finally:
        settings.LLM_PROVIDER = original_provider
        app.dependency_overrides.pop(get_llm_client, None)


def test_human_review_workflow(client, seeded_ticket_and_kb):
    """Verify approve, edit (>=10 chars), reject flow and 409 when already decided."""
    # 1. Generate offline suggestion (pending)
    resp = client.post(f"/api/tickets/{seeded_ticket_and_kb}/suggestion")
    assert resp.status_code == 201
    assert resp.json()["status"] == "pending"

    # 2. Edit validation: < 10 characters rejected with 400
    edit_fail = client.post(
        f"/api/tickets/{seeded_ticket_and_kb}/suggestion/review",
        json={"action": "edit", "edited_response": "Too short"},
    )
    assert edit_fail.status_code == 400

    # 3. Successful edit review
    edit_success = client.post(
        f"/api/tickets/{seeded_ticket_and_kb}/suggestion/review",
        json={
            "action": "edit",
            "edited_response": "This is a comprehensive verified human response exceeding 10 characters.",
            "reviewer_note": "Adjusted tone for customer.",
        },
    )
    assert edit_success.status_code == 200
    sug_data = edit_success.json()
    assert sug_data["status"] == "edited"
    assert "comprehensive verified" in sug_data["edited_response"]

    # Verify ticket status became "reviewed"
    t_resp = client.get(f"/api/tickets/{seeded_ticket_and_kb}")
    assert t_resp.json()["status"] == "reviewed"

    # 4. Modifying already decided suggestion returns 409 Conflict
    re_review = client.post(
        f"/api/tickets/{seeded_ticket_and_kb}/suggestion/review",
        json={"action": "approve"},
    )
    assert re_review.status_code == 409

    # 5. Regenerating a decided suggestion returns 409 Conflict
    regen_resp = client.post(f"/api/tickets/{seeded_ticket_and_kb}/suggestion")
    assert regen_resp.status_code == 409


def test_secret_sanitization():
    """Verify that API keys are completely stripped from error strings."""
    secret = "AIzaSyD-Secret12345"
    err_str = f"Connection error connecting with Authorization: Bearer {secret} to endpoint."
    sanitized = sanitize_secrets(err_str, secret)
    assert secret not in sanitized
    assert "***REDACTED_API_KEY***" in sanitized
