"""Unit tests for Phase 2 ML training, evaluation, and inference."""

import json
import os
import time
import pytest

from app.ml.evaluate import evaluate_classifier, get_misclassifications
from app.ml.inference import TicketClassifier
from app.ml.text import build_ticket_text
from app.ml.train import create_classifier_pipeline, train_baseline

EXPECTED_CATEGORIES = {
    "Database",
    "Network",
    "Access and Authentication",
    "Application Errors",
    "Server and Infrastructure",
    "Performance Issues",
}


@pytest.fixture(scope="module")
def paths():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    active_dir = os.path.join(base_dir, "models", "active")
    return data_dir, active_dir


def test_build_ticket_text_formatting():
    """Verify ticket text concatenation and whitespace normalization."""
    # Title and description only
    t1 = build_ticket_text("  Database slow ", " Queries hanging indefinitely. ")
    assert t1 == "Database slow\nQueries hanging indefinitely."

    # Title, description, and error message
    t2 = build_ticket_text(
        "VPN down",
        "Cannot connect from home.",
        " TLS handshake failed ",
    )
    assert t2 == "VPN down\nCannot connect from home.\nError Log: TLS handshake failed"

    # Empty inputs
    assert build_ticket_text("", "", None) == ""
    assert build_ticket_text("   ", "   ", "   ") == ""


def test_train_baseline_creates_artifacts(paths):
    """Verify that train_baseline executes and writes metadata, metrics, and model.joblib."""
    data_dir, active_dir = paths
    results = train_baseline(data_dir=data_dir, active_dir=active_dir, version="v1")

    assert os.path.exists(results["model_path"])
    assert os.path.exists(results["metrics_path"])
    assert os.path.exists(results["metadata_path"])

    # Verify metadata.json
    with open(results["metadata_path"], "r", encoding="utf-8") as f:
        meta = json.load(f)

    assert meta["version"] == "v1"
    assert "trained_at" in meta
    assert meta["n_train"] > 1000
    assert meta["n_test"] == 360
    assert meta["n_feedback"] == 0
    assert "library_versions" in meta
    assert "scikit_learn" in meta["library_versions"]

    # Verify metrics.json
    with open(results["metrics_path"], "r", encoding="utf-8") as f:
        metrics = json.load(f)

    assert "SYNTHETIC data; not real-world performance" in metrics["disclaimer"]
    act = metrics["active_model"]
    assert 0.80 <= act["accuracy"] <= 0.98
    assert 0.80 <= act["macro_f1"] <= 0.98
    assert set(act["labels"]) == EXPECTED_CATEGORIES
    assert len(act["confusion_matrix"]) == 6
    assert len(act["confusion_matrix"][0]) == 6

    # Verify comparison model (LinearSVC)
    cmp_model = metrics["comparison_model"]
    assert cmp_model["algorithm"] == "LinearSVC"
    assert 0.80 <= cmp_model["accuracy"] <= 0.99


def test_inference_ticket_classifier(paths):
    """Verify TicketClassifier inference, confidence bounds, and top-3 distribution."""
    _, active_dir = paths
    classifier = TicketClassifier(model_dir=active_dir)

    # Empty text rejection
    with pytest.raises(ValueError, match="Ticket text is empty"):
        classifier.predict("", "")

    # Valid prediction on database issue
    pred = classifier.predict(
        title="Postgres deadlock during checkout",
        description="Transactions are failing with deadlock detected error in billing table.",
        error_message="psycopg2.OperationalError: deadlock detected",
    )

    assert pred["category"] in EXPECTED_CATEGORIES
    assert pred["category"] == "Database"
    assert 0.0 <= pred["confidence"] <= 1.0
    assert len(pred["top3"]) == 3
    assert pred["model_version"] == "v1"

    # Probabilities in top3 must be sorted descending
    top3 = pred["top3"]
    assert top3[0]["probability"] >= top3[1]["probability"] >= top3[2]["probability"]
    assert sum(p["probability"] for p in top3) <= 1.0001


def test_inference_hot_reload(paths):
    """Verify that TicketClassifier detects modified model.joblib without restarting."""
    _, active_dir = paths
    classifier = TicketClassifier(model_dir=active_dir)
    initial_mtime = classifier._last_mtime

    # Touch model.joblib to simulate promotion or rollback
    model_path = os.path.join(active_dir, "model.joblib")
    time.sleep(0.05)
    os.utime(model_path, None)

    reloaded = classifier.check_for_reload()
    assert reloaded is True
    assert classifier._last_mtime > initial_mtime
