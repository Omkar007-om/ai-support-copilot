"""Integration tests for Database & Ticket API using in-memory SQLite fixtures."""

import pytest
from app.api.deps import get_classifier
from app.core.config import settings
from app.main import app


def test_health_check_endpoint(client):
    """Verify health endpoint returns 200 OK and model status."""
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "environment" in data
    assert "model_loaded" in data


def test_create_ticket_with_prediction(client):
    """Verify successful ticket creation with automatic model classification."""
    payload = {
        "title": "PostgreSQL replication lag warning",
        "description": "The secondary read replica is lagging 30 minutes behind primary during peak hours.",
        "error_message": "Postgres replication status: walsender process terminated abruptly",
    }
    response = client.post("/api/tickets", json=payload)
    assert response.status_code == 201

    data = response.json()
    assert data["id"] is not None
    assert data["title"] == payload["title"]
    assert data["description"] == payload["description"]
    assert data["status"] in ("new", "classified")

    if data["prediction"]:
        pred = data["prediction"]
        assert pred["category"] == "Database"
        assert 0.0 <= pred["confidence"] <= 1.0
        assert len(pred["top3"]) == 3
        assert pred["is_guess"] is True


def test_create_ticket_validation_failures(client):
    """Verify Pydantic validation rejects too short/long fields with 422."""
    # Title too short (< 3 characters)
    resp = client.post("/api/tickets", json={"title": "DB", "description": "Valid description with over 10 chars."})
    assert resp.status_code == 422

    # Description too short (< 10 characters)
    resp = client.post("/api/tickets", json={"title": "Valid Title", "description": "Too short"})
    assert resp.status_code == 422

    # Error message too long (> 2000 characters)
    resp = client.post(
        "/api/tickets",
        json={
            "title": "Valid Title",
            "description": "Valid description with over 10 characters.",
            "error_message": "E" * 2005,
        },
    )
    assert resp.status_code == 422


def test_resilience_when_classifier_fails(client):
    """Verify that a classifier failure does NOT discard the ticket (status stays 'new')."""
    class BrokenClassifier:
        def predict(self, *args, **kwargs):
            raise RuntimeError("Simulated inference crash")

    app.dependency_overrides[get_classifier] = lambda: BrokenClassifier()

    try:
        payload = {
            "title": "Network routing flapping on switch",
            "description": "VLAN 20 routing flapping continuously every 60 seconds on access switch.",
        }
        response = client.post("/api/tickets", json=payload)
        assert response.status_code == 201
        data = response.json()
        assert data["id"] is not None
        # Must retain ticket and remain in 'new' status without crashing
        assert data["status"] == "new"
        assert data["prediction"] is None

        # Verify ticket was actually persisted in DB
        get_resp = client.get(f"/api/tickets/{data['id']}")
        assert get_resp.status_code == 200
        assert get_resp.json()["status"] == "new"
    finally:
        # Reset dependency override
        app.dependency_overrides.pop(get_classifier, None)


def test_list_and_search_tickets(client):
    """Verify ticket listing, text search (q), category filtering, and pagination."""
    # Insert ticket 1: Database
    client.post(
        "/api/tickets",
        json={
            "title": "MySQL query execution lock",
            "description": "Deadlock encountered on transaction commit in users table.",
            "error_message": "ERROR 1205 (HY000): Lock wait timeout exceeded",
        },
    )

    # Insert ticket 2: Network
    client.post(
        "/api/tickets",
        json={
            "title": "Wi-Fi access point disconnection",
            "description": "Clients in room 402 cannot reach the default gateway on VLAN 10.",
            "error_message": "curl: (28) Connection timed out",
        },
    )

    # List all
    list_all = client.get("/api/tickets")
    assert list_all.status_code == 200
    assert list_all.json()["total"] == 2

    # Search with q="MySQL"
    search_q = client.get("/api/tickets?q=MySQL")
    assert search_q.status_code == 200
    assert search_q.json()["total"] == 1
    assert "MySQL" in search_q.json()["items"][0]["title"]

    # Filter by category="Network"
    filter_cat = client.get("/api/tickets?category=Network")
    assert filter_cat.status_code == 200
    assert filter_cat.json()["total"] == 1
    assert filter_cat.json()["items"][0]["prediction"]["category"] == "Network"

    # Pagination test
    page_resp = client.get("/api/tickets?limit=1&offset=0")
    assert page_resp.status_code == 200
    assert len(page_resp.json()["items"]) == 1
    assert page_resp.json()["total"] == 2


def test_get_ticket_by_id_and_404(client):
    """Verify retrieving a ticket by ID and handling non-existent ID with 404."""
    # Non-existent ID returns 404
    missing_resp = client.get("/api/tickets/99999")
    assert missing_resp.status_code == 404

    # Create and retrieve
    created = client.post(
        "/api/tickets",
        json={
            "title": "Duo MFA push notifications delayed",
            "description": "User mobile devices receive push notifications after 5 minute delay.",
            "error_message": "DuoSecurity.DuoException: 40002 Request timed out",
        },
    ).json()

    fetched = client.get(f"/api/tickets/{created['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["id"] == created["id"]
    assert fetched.json()["title"] == created["title"]


def test_auth_gate_x_api_key(client):
    """Verify that X-API-Key is enforced when settings.API_KEY is configured."""
    original_key = settings.API_KEY
    try:
        # Enable API key
        settings.API_KEY = "demo-super-secret-key"

        payload = {
            "title": "Memory leak on worker node",
            "description": "Node 04 memory usage grew continuously until killed by OOM daemon.",
        }

        # 1. Missing header -> 401 Unauthorized
        resp_missing = client.post("/api/tickets", json=payload)
        assert resp_missing.status_code == 401

        # 2. Invalid header -> 401 Unauthorized
        resp_invalid = client.post(
            "/api/tickets",
            json=payload,
            headers={"X-API-Key": "wrong-key"},
        )
        assert resp_invalid.status_code == 401

        # 3. Valid header -> 201 Created
        resp_valid = client.post(
            "/api/tickets",
            json=payload,
            headers={"X-API-Key": "demo-super-secret-key"},
        )
        assert resp_valid.status_code == 201

    finally:
        # Restore original key state
        settings.API_KEY = original_key


def test_kb_upload_list_and_search(client):
    """Verify KB document multipart upload, document listing, and semantic search endpoints."""
    # 1. Upload markdown document
    md_content = b"# KB-0010: Test Troubleshooting Guide\n\nStep 1: Check server logs.\nStep 2: Restart."
    files = {"file": ("test_guide.md", md_content, "text/markdown")}

    resp = client.post("/api/kb/documents", files=files)
    assert resp.status_code == 201
    doc_data = resp.json()
    assert doc_data["source_id"] == "KB-0001"
    assert "Test Troubleshooting Guide" in doc_data["title"]
    assert doc_data["n_chunks"] >= 1

    # 2. List documents
    list_resp = client.get("/api/kb/documents")
    assert list_resp.status_code == 200
    docs = list_resp.json()
    assert len(docs) == 1
    assert docs[0]["id"] == doc_data["id"]

    # 3. Duplicate title upload returns 409 Conflict
    dup_resp = client.post("/api/kb/documents", files=files)
    assert dup_resp.status_code == 409

    # 4. Semantic search endpoint
    search_resp = client.get("/api/kb/search?q=server+logs&k=3")
    assert search_resp.status_code == 200
    results = search_resp.json()
    assert len(results) >= 1
    assert results[0]["source_id"] == "KB-0001#1"
    assert "server logs" in results[0]["excerpt"].lower()


def test_get_stats_endpoint(client):
    """Verify /api/stats returns counts, awaiting review count, and category distribution."""
    # Create a ticket first
    payload = {
        "title": "Database connection refused error",
        "description": "PostgreSQL server refused connection on port 5432 after network firewall restart.",
        "error_message": "psycopg2.OperationalError: could not connect to server: Connection refused",
    }
    create_resp = client.post("/api/tickets", json=payload)
    assert create_resp.status_code == 201

    stats_resp = client.get("/api/stats")
    assert stats_resp.status_code == 200
    stats = stats_resp.json()
    assert stats["total_tickets"] >= 1
    assert "awaiting_review" in stats
    assert isinstance(stats["category_distribution"], list)
    assert len(stats["category_distribution"]) >= 6

    # Verify category counts map structure
    cats = {item["category"]: item["count"] for item in stats["category_distribution"]}
    assert "Database" in cats
    assert cats["Database"] >= 1


def test_get_model_endpoint(client):
    """Verify /api/model returns active model metadata and evaluation metrics."""
    resp = client.get("/api/model")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] in ("loaded", "not_loaded")
    assert "version" in data

    if data["status"] == "loaded":
        assert data["metadata"] is not None
        assert data["metrics"] is not None
        assert "active_algorithm" in data["metadata"]
        assert "active_model" in data["metrics"]
        assert data["metrics"]["active_model"]["accuracy"] > 0.8
        assert "SYNTHETIC data" in data["metrics"]["disclaimer"]


def test_unknown_api_route_returns_404(client):
    """Verify unknown /api/* paths return 404 rather than falling back to SPA index.html."""
    resp = client.get("/api/does-not-exist")
    assert resp.status_code == 404


def test_spa_root_served_when_built(client):
    """Verify SPA index.html is served at / when frontend/dist/index.html is present."""
    from app.main import _INDEX_HTML

    if _INDEX_HTML.is_file():
        resp = client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")


def test_parse_cors_origins_env(monkeypatch):
    """Verify CORS_ORIGINS environment variable parsing."""
    from app.core.config import _parse_cors_origins

    monkeypatch.setenv("CORS_ORIGINS", "https://example.com, https://app.example.com")
    assert _parse_cors_origins() == ["https://example.com", "https://app.example.com"]



