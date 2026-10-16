"""Controlled model retraining, promotion gate, rollback, and test-set leakage guard (Phase 8).

ARCHITECTURE & MLOPS DESIGN:
- Training Data Composition: Base synthetic training set + verified human feedback only.
- Test-Set Leakage Guard: Any feedback sample with TF-IDF cosine similarity >= 0.85
  to any test row is strictly excluded from retraining.
- Promotion Gate:
    1. Candidate Macro F1 >= Active Model Macro F1
    2. No individual category F1 drops by > 0.05
- Atomic Promotion: Active model archived first; candidate files copied with copyfile
  (not copy2); model.joblib written LAST to trigger zero-downtime hot-reloading.
- Rollback: Reverts active model to latest archived version.
"""

import argparse
import json
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sqlalchemy.orm import Session

from app.db.models import Feedback, ModelVersion, Ticket, utc_now
from app.db.session import SessionLocal
from app.ml.evaluate import evaluate_classifier
from app.ml.text import build_ticket_text
from app.ml.train import create_classifier_pipeline


def compute_test_set_leakage(
    feedback_texts: List[str],
    test_texts: List[str],
    threshold: float = 0.85,
) -> Tuple[List[int], List[int]]:
    """Identify feedback samples that closely leak or duplicate test-set tickets.

    Args:
        feedback_texts: List of constructed text strings from human feedback.
        test_texts: List of held-out benchmark test set texts.
        threshold: Cosine similarity cutoff (default: 0.85).

    Returns:
        Tuple of (usable_indices, excluded_indices).
    """
    if not feedback_texts or not test_texts:
        return list(range(len(feedback_texts))), []

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    X_test_vec = vectorizer.fit_transform(test_texts)
    X_fb_vec = vectorizer.transform(feedback_texts)

    # Cosine similarity matrix between feedback (rows) and test (columns)
    sim_matrix = (X_fb_vec @ X_test_vec.T).toarray()

    usable_indices: List[int] = []
    excluded_indices: List[int] = []

    for idx, row in enumerate(sim_matrix):
        max_sim = float(row.max()) if len(row) > 0 else 0.0
        if max_sim >= threshold:
            excluded_indices.append(idx)
        else:
            usable_indices.append(idx)

    return usable_indices, excluded_indices


def evaluate_promotion_criteria(
    active_macro_f1: float,
    candidate_macro_f1: float,
    active_per_cat: Dict[str, Any],
    candidate_per_cat: Dict[str, Any],
    max_allowable_drop: float = 0.05,
) -> Tuple[bool, str]:
    """Evaluate candidate model against active model using pre-defined promotion gates.

    Returns:
        Tuple of (promoted: bool, decision_reason: str).
    """
    # Gate 1: Candidate overall Macro F1 must not fall below active Macro F1
    if candidate_macro_f1 < active_macro_f1:
        diff = active_macro_f1 - candidate_macro_f1
        return (
            False,
            f"Rejected: Candidate Macro F1 ({candidate_macro_f1:.4f}) is below active model Macro F1 ({active_macro_f1:.4f}) by {diff:.4f}.",
        )

    # Gate 2: No single category's F1 can drop by more than max_allowable_drop (0.05)
    for cat, act_metric in active_per_cat.items():
        act_f1 = act_metric.get("f1", 0.0)
        cand_f1 = candidate_per_cat.get(cat, {}).get("f1", 0.0)
        drop = act_f1 - cand_f1
        if drop > max_allowable_drop:
            return (
                False,
                f"Rejected: Category '{cat}' F1 dropped by {drop:.4f} ({act_f1:.4f} -> {cand_f1:.4f}), exceeding allowable threshold of {max_allowable_drop:.4f}.",
            )

    return (
        True,
        f"Promoted: Candidate Macro F1 ({candidate_macro_f1:.4f} >= active {active_macro_f1:.4f}) and all categories within {max_allowable_drop:.2f} allowable degradation limit.",
    )


def rollback_model(
    active_dir: str,
    archive_dir: str,
    db: Optional[Session] = None,
) -> Tuple[bool, str]:
    """Restore the latest archived model version to models/active.

    Returns:
        Tuple of (success: bool, message: str).
    """
    if not os.path.exists(archive_dir):
        return False, f"Archive directory does not exist: {archive_dir}"

    archived_versions = [
        d for d in os.listdir(archive_dir)
        if os.path.isdir(os.path.join(archive_dir, d)) and not d.startswith(".")
    ]

    if not archived_versions:
        return False, "Rollback aborted: No archived versions available in models/archive/."

    # Sort to find latest version (e.g. v1, v2...)
    archived_versions.sort(key=lambda v: int(v.replace("v", "")) if v.replace("v", "").isdigit() else v)
    target_version = archived_versions[-1]
    target_dir = os.path.join(archive_dir, target_version)

    # Verify target artifacts exist
    target_joblib = os.path.join(target_dir, "model.joblib")
    if not os.path.exists(target_joblib):
        return False, f"Target archive version {target_version} is missing model.joblib."

    # Read current active version
    active_meta_path = os.path.join(active_dir, "metadata.json")
    current_active_version = "unknown"
    if os.path.exists(active_meta_path):
        try:
            with open(active_meta_path, "r", encoding="utf-8") as f:
                current_active_version = json.load(f).get("version", "unknown")
        except Exception:
            pass

    # Copy files using shutil.copyfile (writing model.joblib last for mtime reload)
    os.makedirs(active_dir, exist_ok=True)
    for fname in ["metadata.json", "metrics.json"]:
        src = os.path.join(target_dir, fname)
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(active_dir, fname))

    shutil.copyfile(target_joblib, os.path.join(active_dir, "model.joblib"))

    # Update database record if session provided
    if db:
        # Mark current active as rolled_back
        curr_rec = db.query(ModelVersion).filter(ModelVersion.version == current_active_version).first()
        if curr_rec:
            curr_rec.status = "rolled_back"

        # Mark restored version as active
        restored_rec = db.query(ModelVersion).filter(ModelVersion.version == target_version).first()
        if restored_rec:
            restored_rec.status = "active"
            restored_rec.decision_reason = f"Restored active status via rollback from {current_active_version}."
        db.commit()

    return True, f"Successfully rolled back from {current_active_version} to {target_version}."


def retrain_pipeline(
    backend_dir: Optional[str] = None,
    dry_run: bool = False,
    min_new: int = 10,
    force: bool = False,
    rollback: bool = False,
    db: Optional[Session] = None,
) -> Dict[str, Any]:
    """Execute complete controlled retraining and promotion workflow.

    Args:
        backend_dir: Path to backend root directory.
        dry_run: If True, tests candidate without modifying active artifacts or database.
        min_new: Minimum usable feedback examples required to train (default: 10).
        force: If True, bypasses the min_new feedback threshold.
        rollback: If True, executes model rollback instead of retraining.
        db: Optional SQLAlchemy Session. If omitted, creates and manages one.

    Returns:
        Structured dictionary summarizing execution telemetry and decisions.
    """
    if backend_dir is None:
        backend_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    data_dir = os.path.join(backend_dir, "data")
    models_dir = os.path.join(backend_dir, "models")
    active_dir = os.path.join(models_dir, "active")
    archive_dir = os.path.join(models_dir, "archive")
    candidates_dir = os.path.join(models_dir, "candidates")

    close_db_at_end = False
    if db is None:
        db = SessionLocal()
        close_db_at_end = True

    try:
        # 1. Handle Rollback option
        if rollback:
            success, msg = rollback_model(active_dir=active_dir, archive_dir=archive_dir, db=db)
            return {"status": "rollback", "success": success, "message": msg}

        # 2. Load fixed train and test sets
        train_path = os.path.join(data_dir, "tickets_train.csv")
        test_path = os.path.join(data_dir, "tickets_test.csv")
        if not os.path.exists(train_path) or not os.path.exists(test_path):
            raise FileNotFoundError("Base dataset not found in data directory.")

        base_train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)

        # 3. Query verified human feedback
        feedback_rows = (
            db.query(Feedback, Ticket)
            .join(Ticket, Feedback.ticket_id == Ticket.id)
            .filter(Feedback.trainable == True)
            .all()
        )

        fb_texts: List[str] = []
        fb_labels: List[str] = []
        for fb, t in feedback_rows:
            # Construct text from verified ticket
            txt = build_ticket_text(t.title, t.description, t.error_message)
            fb_texts.append(txt)
            # Use human corrected category as ground truth (NEVER unverified prediction)
            fb_labels.append(fb.corrected_category)

        # 4. Check for test-set leakage
        test_texts = [
            build_ticket_text(row["title"], row["description"], row.get("error_message"))
            for _, row in test_df.iterrows()
        ]
        usable_fb_indices, excluded_leakage_indices = compute_test_set_leakage(
            feedback_texts=fb_texts,
            test_texts=test_texts,
            threshold=0.85,
        )

        n_usable_feedback = len(usable_fb_indices)
        n_excluded_leakage = len(excluded_leakage_indices)

        # 5. Check min_new threshold
        if n_usable_feedback < min_new and not force:
            msg = (
                f"Skipping retraining: found {n_usable_feedback} usable feedback samples "
                f"({n_excluded_leakage} excluded due to test leakage >= 0.85). "
                f"Minimum required is {min_new}. Use --force to proceed anyway."
            )
            return {
                "status": "skipped",
                "reason": "insufficient_feedback",
                "n_usable_feedback": n_usable_feedback,
                "n_excluded_leakage": n_excluded_leakage,
                "message": msg,
            }

        # 6. Read active model version and metadata
        active_meta_path = os.path.join(active_dir, "metadata.json")
        active_version = "v1"
        if os.path.exists(active_meta_path):
            try:
                with open(active_meta_path, "r", encoding="utf-8") as f:
                    active_version = json.load(f).get("version", "v1")
            except Exception:
                active_version = "v1"

        # Determine candidate version (e.g. v2, v3...)
        cand_ver_num = 2
        if active_version.startswith("v") and active_version[1:].isdigit():
            cand_ver_num = int(active_version[1:]) + 1
        candidate_version = f"v{cand_ver_num}"

        # 7. Construct candidate training dataset
        base_X_train = [
            build_ticket_text(row["title"], row["description"], row.get("error_message"))
            for _, row in base_train_df.iterrows()
        ]
        base_y_train = base_train_df["category"].tolist()

        candidate_X_train = list(base_X_train)
        candidate_y_train = list(base_y_train)

        for idx in usable_fb_indices:
            candidate_X_train.append(fb_texts[idx])
            candidate_y_train.append(fb_labels[idx])

        # 8. Train Candidate Model Pipeline
        candidate_pipeline = create_classifier_pipeline(algorithm="logistic_regression")
        candidate_pipeline.fit(candidate_X_train, candidate_y_train)

        # 9. Evaluate Active vs Candidate on the SAME fixed test set
        y_test = test_df["category"].tolist()

        active_joblib_path = os.path.join(active_dir, "model.joblib")
        if not os.path.exists(active_joblib_path):
            raise FileNotFoundError(f"Active model not found at {active_joblib_path}.")

        active_pipeline = joblib.load(active_joblib_path)
        active_metrics = evaluate_classifier(active_pipeline, test_texts, y_test)
        candidate_metrics = evaluate_classifier(candidate_pipeline, test_texts, y_test)

        # 10. Promotion Gate Decision
        promoted, decision_reason = evaluate_promotion_criteria(
            active_macro_f1=active_metrics["macro_f1"],
            candidate_macro_f1=candidate_metrics["macro_f1"],
            active_per_cat=active_metrics["per_category"],
            candidate_per_cat=candidate_metrics["per_category"],
            max_allowable_drop=0.05,
        )

        now_utc = datetime.now(timezone.utc)

        candidate_metadata = {
            "version": candidate_version,
            "trained_at": now_utc.isoformat(),
            "n_train": len(candidate_X_train),
            "n_base_train": len(base_X_train),
            "n_feedback": n_usable_feedback,
            "n_excluded_leakage": n_excluded_leakage,
            "n_test": len(test_texts),
            "active_algorithm": "LogisticRegression(ngram_range=(1,2), min_df=2, sublinear_tf=True)",
            "library_versions": {
                "python": platform.python_version(),
                "scikit_learn": sklearn.__version__,
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "joblib": joblib.__version__,
            },
        }

        candidate_metrics_data = {
            "disclaimer": "SYNTHETIC data; not real-world performance.",
            "version": candidate_version,
            "evaluated_at": now_utc.isoformat(),
            "active_model": candidate_metrics,
        }

        # Save candidate artifacts in models/candidates/<version>/
        cand_dir = os.path.join(candidates_dir, candidate_version)
        os.makedirs(cand_dir, exist_ok=True)

        cand_meta_path = os.path.join(cand_dir, "metadata.json")
        cand_metrics_path = os.path.join(cand_dir, "metrics.json")
        cand_joblib_path = os.path.join(cand_dir, "model.joblib")

        with open(cand_meta_path, "w", encoding="utf-8") as f:
            json.dump(candidate_metadata, f, indent=2)
        with open(cand_metrics_path, "w", encoding="utf-8") as f:
            json.dump(candidate_metrics_data, f, indent=2)
        joblib.dump(candidate_pipeline, cand_joblib_path)

        if dry_run:
            return {
                "status": "dry_run",
                "promoted": promoted,
                "candidate_version": candidate_version,
                "active_version": active_version,
                "active_macro_f1": active_metrics["macro_f1"],
                "candidate_macro_f1": candidate_metrics["macro_f1"],
                "n_usable_feedback": n_usable_feedback,
                "n_excluded_leakage": n_excluded_leakage,
                "decision_reason": f"DRY-RUN: {decision_reason}",
            }

        if promoted:
            # Step A: Archive active model
            arch_dir = os.path.join(archive_dir, active_version)
            os.makedirs(arch_dir, exist_ok=True)
            for fname in ["metadata.json", "metrics.json", "model.joblib"]:
                src = os.path.join(active_dir, fname)
                if os.path.exists(src):
                    shutil.copyfile(src, os.path.join(arch_dir, fname))

            # Update DB record for active model -> archived
            act_db_rec = db.query(ModelVersion).filter(ModelVersion.version == active_version).first()
            if act_db_rec:
                act_db_rec.status = "archived"

            # Step B: Promote candidate to active (shutil.copyfile, model.joblib written LAST)
            shutil.copyfile(cand_meta_path, os.path.join(active_dir, "metadata.json"))
            shutil.copyfile(cand_metrics_path, os.path.join(active_dir, "metrics.json"))
            # Copy model.joblib LAST to update modified timestamp
            shutil.copyfile(cand_joblib_path, os.path.join(active_dir, "model.joblib"))

            # Step C: Record candidate in DB as active
            cand_db_rec = ModelVersion(
                version=candidate_version,
                status="active",
                trained_at=now_utc,
                n_train=len(candidate_X_train),
                n_feedback=n_usable_feedback,
                n_test=len(test_texts),
                metrics=candidate_metrics,
                decision_reason=decision_reason,
            )
            db.add(cand_db_rec)
            db.commit()

            return {
                "status": "promoted",
                "promoted": True,
                "candidate_version": candidate_version,
                "previous_version": active_version,
                "active_macro_f1": active_metrics["macro_f1"],
                "candidate_macro_f1": candidate_metrics["macro_f1"],
                "n_usable_feedback": n_usable_feedback,
                "n_excluded_leakage": n_excluded_leakage,
                "decision_reason": decision_reason,
            }
        else:
            # Candidate rejected
            cand_db_rec = ModelVersion(
                version=candidate_version,
                status="rejected",
                trained_at=now_utc,
                n_train=len(candidate_X_train),
                n_feedback=n_usable_feedback,
                n_test=len(test_texts),
                metrics=candidate_metrics,
                decision_reason=decision_reason,
            )
            db.add(cand_db_rec)
            db.commit()

            return {
                "status": "rejected",
                "promoted": False,
                "candidate_version": candidate_version,
                "active_version": active_version,
                "active_macro_f1": active_metrics["macro_f1"],
                "candidate_macro_f1": candidate_metrics["macro_f1"],
                "n_usable_feedback": n_usable_feedback,
                "n_excluded_leakage": n_excluded_leakage,
                "decision_reason": decision_reason,
            }

    finally:
        if close_db_at_end:
            db.close()


def main() -> None:
    """CLI entrypoint for controlled retraining, evaluation, and rollback."""
    parser = argparse.ArgumentParser(
        description="Controlled model retraining pipeline with leakage guards and promotion gates."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Evaluate candidate model without altering active artifacts or database records.",
    )
    parser.add_argument(
        "--min-new",
        type=int,
        default=10,
        help="Minimum number of usable human feedback samples required (default: 10).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Bypass the min-new feedback sample requirement.",
    )
    parser.add_argument(
        "--rollback",
        action="store_true",
        help="Restore the latest archived model version to models/active.",
    )

    args = parser.parse_args()

    print("================================================================================")
    print("AI Support Copilot: Controlled Model Retraining Pipeline (Phase 8)")
    print("================================================================================")

    res = retrain_pipeline(
        dry_run=args.dry_run,
        min_new=args.min_new,
        force=args.force,
        rollback=args.rollback,
    )

    status = res.get("status")
    if status == "rollback":
        print(f"ROLLBACK STATUS: {'SUCCESS' if res.get('success') else 'FAILED'}")
        print(res.get("message"))
    elif status == "skipped":
        print("RETRAINING SKIPPED:")
        print(res.get("message"))
    elif status == "dry_run":
        print("DRY-RUN EVALUATION COMPLETED:")
        print(f"Candidate Version: {res.get('candidate_version')}")
        print(f"Usable Feedback:   {res.get('n_usable_feedback')} (Excluded Leakage: {res.get('n_excluded_leakage')})")
        print(f"Active Macro F1:   {res.get('active_macro_f1', 0):.4f}")
        print(f"Candidate Macro F1:{res.get('candidate_macro_f1', 0):.4f}")
        print(f"Decision:          {res.get('decision_reason')}")
    elif status == "promoted":
        print("CANDIDATE PROMOTED:")
        print(f"New Active Version: {res.get('candidate_version')} (Archived: {res.get('previous_version')})")
        print(f"Active Macro F1:    {res.get('candidate_macro_f1', 0):.4f} (Previous: {res.get('active_macro_f1', 0):.4f})")
        print(f"Feedback Incorporated: {res.get('n_usable_feedback')}")
        print(f"Reason:             {res.get('decision_reason')}")
    elif status == "rejected":
        print("CANDIDATE REJECTED:")
        print(f"Candidate Version:  {res.get('candidate_version')} (Active retained: {res.get('active_version')})")
        print(f"Candidate Macro F1: {res.get('candidate_macro_f1', 0):.4f} (Active: {res.get('active_macro_f1', 0):.4f})")
        print(f"Reason:             {res.get('decision_reason')}")
    print("================================================================================")


if __name__ == "__main__":
    main()
