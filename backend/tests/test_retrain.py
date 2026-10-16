"""Integration tests for Phase 8 controlled retraining, promotion gates, leakage guards, and rollback."""

import json
import os
import shutil
import time
import pytest

from app.db.models import Feedback, ModelVersion, Prediction, Ticket
from app.ml.retrain import (
    compute_test_set_leakage,
    evaluate_promotion_criteria,
    retrain_pipeline,
    rollback_model,
)


def test_dry_run_changes_nothing(db_session, tmp_path):
    """Verify that a dry run evaluates candidate models without touching active models or database."""
    # Setup temporary directories
    test_models = tmp_path / "models"
    active_dir = test_models / "active"
    archive_dir = test_models / "archive"
    candidates_dir = test_models / "candidates"
    active_dir.mkdir(parents=True)
    archive_dir.mkdir(parents=True)
    candidates_dir.mkdir(parents=True)

    # Copy real active model to temp active
    backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    real_active = os.path.join(backend_dir, "models", "active")
    for f in ["metadata.json", "metrics.json", "model.joblib"]:
        shutil.copyfile(os.path.join(real_active, f), active_dir / f)

    mtime_before = os.path.getmtime(active_dir / "model.joblib")

    # Run dry run
    res = retrain_pipeline(
        backend_dir=backend_dir,
        dry_run=True,
        force=True,
        db=db_session,
    )

    assert res["status"] == "dry_run"
    assert "DRY-RUN" in res["decision_reason"]

    # Active model timestamp and files must be completely unchanged
    mtime_after = os.path.getmtime(active_dir / "model.joblib")
    assert mtime_before == mtime_after

    # No new active record in DB
    recs = db_session.query(ModelVersion).filter(ModelVersion.version == "v2").all()
    assert len(recs) == 0


def test_unverified_predictions_never_used(db_session):
    """Verify that tickets with unverified model predictions but no human feedback are never used."""
    # Insert ticket with prediction ONLY
    ticket = Ticket(
        title="Unverified ticket title",
        description="Unverified description that should never enter retraining.",
        status="new",
    )
    db_session.add(ticket)
    db_session.flush()

    pred = Prediction(
        ticket_id=ticket.id,
        category="Network",
        confidence=0.88,
        top3=[{"category": "Network", "probability": 0.88}],
        model_version="v1",
    )
    db_session.add(pred)
    db_session.commit()

    # Query feedback in retraining - should find 0 usable feedback samples
    backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    res = retrain_pipeline(
        backend_dir=backend_dir,
        dry_run=True,
        force=False,
        min_new=5,
        db=db_session,
    )

    assert res["status"] == "skipped"
    assert res["n_usable_feedback"] == 0


def test_test_set_leakage_excluded(db_session):
    """Verify that feedback samples with cosine similarity >= 0.85 to test rows are strictly excluded."""
    # 1. Direct unit test of leakage function
    test_texts = [
        "PostgreSQL database query deadlock on order checkout table with row locks",
        "VPN tunnel connection dropping constantly during video conferencing calls",
    ]
    # Identical or near identical sample
    leaking_feedback = [
        "PostgreSQL database query deadlock on order checkout table with row locks and timeout",
        "Totally unrelated new symptom for billing system",
    ]

    usable, excluded = compute_test_set_leakage(leaking_feedback, test_texts, threshold=0.85)
    assert 0 in excluded  # Leaking row excluded
    assert 1 in usable    # Unrelated row kept
    assert len(usable) == 1
    assert len(excluded) == 1


def test_promotion_criteria_logic():
    """Verify strict promotion gates: Macro F1 must not drop, and no category drops > 0.05."""
    active_per_cat = {
        "Database": {"f1": 0.94},
        "Network": {"f1": 0.92},
        "Application Errors": {"f1": 0.90},
    }

    # Case 1: Candidate has higher Macro F1 and stable categories -> Promoted
    cand_per_cat_pass = {
        "Database": {"f1": 0.95},
        "Network": {"f1": 0.92},
        "Application Errors": {"f1": 0.91},
    }
    promoted, reason = evaluate_promotion_criteria(
        active_macro_f1=0.920,
        candidate_macro_f1=0.926,
        active_per_cat=active_per_cat,
        candidate_per_cat=cand_per_cat_pass,
    )
    assert promoted is True
    assert "Promoted" in reason

    # Case 2: Candidate has lower Macro F1 -> Rejected
    promoted, reason = evaluate_promotion_criteria(
        active_macro_f1=0.920,
        candidate_macro_f1=0.910,
        active_per_cat=active_per_cat,
        candidate_per_cat=cand_per_cat_pass,
    )
    assert promoted is False
    assert "Rejected" in reason
    assert "below active" in reason

    # Case 3: Candidate has higher Macro F1, but one category degrades by > 0.05 -> Rejected
    cand_per_cat_fail_category = {
        "Database": {"f1": 0.98},
        "Network": {"f1": 0.85},  # Dropped from 0.92 by 0.07 > 0.05
        "Application Errors": {"f1": 0.95},
    }
    promoted, reason = evaluate_promotion_criteria(
        active_macro_f1=0.920,
        candidate_macro_f1=0.926,
        active_per_cat=active_per_cat,
        candidate_per_cat=cand_per_cat_fail_category,
    )
    assert promoted is False
    assert "Network" in reason
    assert "exceeding allowable threshold" in reason


def test_rollback_workflow(tmp_path, db_session):
    """Verify that rollback restores the latest archived version and updates records."""
    active_dir = tmp_path / "active"
    archive_dir = tmp_path / "archive"
    active_dir.mkdir(parents=True)
    archive_dir.mkdir(parents=True)

    # Setup active as v2
    (active_dir / "metadata.json").write_text(json.dumps({"version": "v2"}), encoding="utf-8")
    (active_dir / "metrics.json").write_text(json.dumps({"f1": 0.94}), encoding="utf-8")
    (active_dir / "model.joblib").write_text("model_v2_payload", encoding="utf-8")

    # Setup archive with v1
    v1_archive = archive_dir / "v1"
    v1_archive.mkdir(parents=True)
    (v1_archive / "metadata.json").write_text(json.dumps({"version": "v1"}), encoding="utf-8")
    (v1_archive / "metrics.json").write_text(json.dumps({"f1": 0.93}), encoding="utf-8")
    (v1_archive / "model.joblib").write_text("model_v1_payload", encoding="utf-8")

    # Seed DB records
    v1_rec = ModelVersion(
        version="v1",
        status="archived",
        n_train=1000,
        n_feedback=0,
        n_test=300,
        metrics={},
        decision_reason="Archived after v2 promotion",
    )
    v2_rec = ModelVersion(
        version="v2",
        status="active",
        n_train=1010,
        n_feedback=10,
        n_test=300,
        metrics={},
        decision_reason="Active model",
    )
    db_session.add_all([v1_rec, v2_rec])
    db_session.commit()

    # Execute rollback
    success, msg = rollback_model(
        active_dir=str(active_dir),
        archive_dir=str(archive_dir),
        db=db_session,
    )

    assert success is True
    assert "Successfully rolled back" in msg

    # Verify active files now match v1
    with open(active_dir / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["version"] == "v1"
    assert (active_dir / "model.joblib").read_text(encoding="utf-8") == "model_v1_payload"

    # Verify DB statuses
    db_session.refresh(v1_rec)
    db_session.refresh(v2_rec)
    assert v1_rec.status == "active"
    assert v2_rec.status == "rolled_back"


def test_api_reloads_promoted_model_without_restart(client, tmp_path):
    """Verify that when active model.joblib is updated on disk, the running API reloads automatically."""
    # 1. Initial health check returns v1
    resp1 = client.get("/api/health")
    assert resp1.status_code == 200
    assert resp1.json()["model_loaded"] is True
    assert resp1.json()["model_version"] == "v1"

    # 2. Get classifier instance from dependency
    from app.api.deps import get_classifier
    clf = get_classifier()
    assert clf is not None
    assert clf.version == "v1"

    # Simulate atomic promotion by updating metadata to v2 and touching model.joblib
    meta_path = clf.metadata_path
    joblib_path = clf.model_path

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    original_version = meta["version"]
    try:
        meta["version"] = "v2"
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f)

        # Update mtime on model.joblib
        time.sleep(0.05)
        os.utime(joblib_path, None)

        # 3. Next health request triggers hot-reload without restarting server
        resp2 = client.get("/api/health")
        assert resp2.status_code == 200
        assert resp2.json()["model_version"] == "v2"

    finally:
        # Restore original version
        meta["version"] = original_version
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f)
        os.utime(joblib_path, None)
        client.get("/api/health")
