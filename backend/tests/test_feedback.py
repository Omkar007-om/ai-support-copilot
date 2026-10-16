"""Integration tests for verified human feedback and active learning data flywheel (Phase 7)."""

import pytest


def test_get_categories_endpoint(client):
    """Verify /api/categories returns the active model classes or 6 standard classes."""
    resp = client.get("/api/categories")
    assert resp.status_code == 200
    categories = resp.json()
    assert isinstance(categories, list)
    assert len(categories) == 6
    assert "Database" in categories
    assert "Network" in categories
    assert "Access and Authentication" in categories


def test_submit_feedback_confirm_correct(client):
    """Verify human reviewer confirming a model prediction stores verified ground truth."""
    # 1. Create ticket
    payload = {
        "title": "PostgreSQL database deadlocks on invoice generation",
        "description": "Background invoice worker transactions are waiting on row lock timeouts.",
        "error_message": "psycopg2.errors.DeadlockDetected: deadlock detected",
    }
    create_resp = client.post("/api/tickets", json=payload)
    assert create_resp.status_code == 201
    ticket_id = create_resp.json()["id"]

    # 2. Submit feedback confirming correct prediction
    fb_payload = {
        "corrected_category": "Database",
        "is_correct": True,
        "note": "Confirmed by senior DBA: deadlock query lock contention.",
        "trainable": True,
    }
    fb_resp = client.post(f"/api/tickets/{ticket_id}/feedback", json=fb_payload)
    assert fb_resp.status_code == 200
    fb_data = fb_resp.json()

    assert fb_data["id"] is not None
    assert fb_data["ticket_id"] == ticket_id
    assert fb_data["predicted_category"] == "Database"
    assert fb_data["corrected_category"] == "Database"
    assert fb_data["is_correct"] is True
    assert fb_data["trainable"] is True
    assert "Confirmed by senior DBA" in fb_data["note"]


def test_submit_feedback_category_correction(client):
    """Verify human operator correcting a misclassification preserves both categories separately."""
    payload = {
        "title": "VPN client connection dropping after password rotation",
        "description": "Remote user cannot access internal staging servers through the office gateway.",
    }
    create_resp = client.post("/api/tickets", json=payload)
    assert create_resp.status_code == 201
    ticket_id = create_resp.json()["id"]
    predicted_cat = create_resp.json()["prediction"]["category"]

    # Operator corrects the category to Access and Authentication
    correction_payload = {
        "corrected_category": "Access and Authentication",
        "note": "Credential expiry issue rather than network routing error.",
        "trainable": True,
    }
    fb_resp = client.post(f"/api/tickets/{ticket_id}/feedback", json=correction_payload)
    assert fb_resp.status_code == 200
    fb_data = fb_resp.json()

    assert fb_data["ticket_id"] == ticket_id
    assert fb_data["predicted_category"] == predicted_cat
    assert fb_data["corrected_category"] == "Access and Authentication"
    # When predicted != corrected, is_correct is automatically evaluated or stored
    assert fb_data["is_correct"] == (predicted_cat == "Access and Authentication")
    assert fb_data["trainable"] is True


def test_submit_feedback_rejects_unknown_category(client):
    """Verify submitting an unknown category returns 400 Bad Request."""
    payload = {
        "title": "Random system error on cluster",
        "description": "System encountered an unexpected exception while starting up worker.",
    }
    create_resp = client.post("/api/tickets", json=payload)
    ticket_id = create_resp.json()["id"]

    invalid_payload = {
        "corrected_category": "Quantum Computing Anomaly",
        "note": "Invalid category test",
    }
    resp = client.post(f"/api/tickets/{ticket_id}/feedback", json=invalid_payload)
    assert resp.status_code == 400
    assert "Unknown category" in resp.json()["detail"]


def test_submit_feedback_upsert_behavior(client):
    """Verify that multiple feedback submissions for the same ticket update the existing record."""
    payload = {
        "title": "High memory consumption on worker node",
        "description": "Node memory usage exceeded 90% leading to pod evictions.",
    }
    create_resp = client.post("/api/tickets", json=payload)
    ticket_id = create_resp.json()["id"]

    # First submission
    resp1 = client.post(
        f"/api/tickets/{ticket_id}/feedback",
        json={"corrected_category": "Performance Issues", "note": "Initial assessment."},
    )
    assert resp1.status_code == 200
    feedback_id_1 = resp1.json()["id"]
    assert resp1.json()["corrected_category"] == "Performance Issues"

    # Second submission (update/upsert)
    resp2 = client.post(
        f"/api/tickets/{ticket_id}/feedback",
        json={
            "corrected_category": "Server and Infrastructure",
            "note": "Updated after discovering hardware kernel memory leak.",
            "trainable": True,
        },
    )
    assert resp2.status_code == 200
    feedback_id_2 = resp2.json()["id"]

    # ID must be identical (upsert)
    assert feedback_id_1 == feedback_id_2
    assert resp2.json()["corrected_category"] == "Server and Infrastructure"
    assert "hardware kernel memory leak" in resp2.json()["note"]


def test_ticket_detail_includes_verified_feedback(client):
    """Verify GET /api/tickets/{id} includes attached feedback record."""
    payload = {
        "title": "Database connection pool exhausted",
        "description": "Too many open client connections cause timeout on API server.",
    }
    create_resp = client.post("/api/tickets", json=payload)
    ticket_id = create_resp.json()["id"]

    # Submit feedback
    client.post(
        f"/api/tickets/{ticket_id}/feedback",
        json={"corrected_category": "Database", "is_correct": True, "note": "Verified"},
    )

    # Fetch ticket
    get_resp = client.get(f"/api/tickets/{ticket_id}")
    assert get_resp.status_code == 200
    ticket_data = get_resp.json()
    assert ticket_data["feedback"] is not None
    assert ticket_data["feedback"]["corrected_category"] == "Database"
    assert ticket_data["feedback"]["is_correct"] is True
