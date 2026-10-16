"""Operational workflow KPI and human-in-the-loop review report script.

Analyzes tickets, suggestions, and verified human feedback in `data/copilot.db` to measure:
1. Ticket triage completion rate
2. Suggestion status distribution (pending, approved, edited, rejected, superseded)
3. Model accuracy in production (human feedback confirmation vs category correction rate)
4. Copilot suggestion utility (% approved without changes vs % requiring edits)
5. Estimated Tier-1 analyst time saved (clearly labelled with explicit stated assumptions)

Produces:
- Console summary
- `reports/workflow_report.txt`

Usage:
    python -m scripts.workflow_report
"""

import os
from typing import Any, Dict
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.db.models import Feedback, Prediction, Suggestion, Ticket
from app.db.session import SessionLocal


def generate_workflow_report() -> Dict[str, Any]:
    backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    reports_dir = os.path.join(backend_dir, "reports")
    os.makedirs(reports_dir, exist_ok=True)

    db: Session = SessionLocal()
    try:
        # 1. Ticket Counts
        total_tickets = db.query(func.count(Ticket.id)).scalar() or 0
        total_predictions = db.query(func.count(Prediction.id)).scalar() or 0
        total_suggestions = db.query(func.count(Suggestion.id)).scalar() or 0
        total_feedback = db.query(func.count(Feedback.id)).scalar() or 0

        # 2. Suggestion Status Breakdown
        status_counts = {
            "pending": 0,
            "approved": 0,
            "edited": 0,
            "rejected": 0,
            "superseded": 0,
        }
        raw_status = (
            db.query(Suggestion.status, func.count(Suggestion.id))
            .group_by(Suggestion.status)
            .all()
        )
        for st, count in raw_status:
            status_counts[st] = count

        reviewed_suggestions = status_counts["approved"] + status_counts["edited"] + status_counts["rejected"]

        # 3. Model Accuracy in Production via Human Feedback
        correct_feedback = db.query(func.count(Feedback.id)).filter(Feedback.is_correct == True).scalar() or 0
        corrected_feedback = db.query(func.count(Feedback.id)).filter(Feedback.is_correct == False).scalar() or 0

        human_verified_accuracy = (
            (correct_feedback / total_feedback * 100.0) if total_feedback > 0 else 0.0
        )
        correction_rate = (
            (corrected_feedback / total_feedback * 100.0) if total_feedback > 0 else 0.0
        )

        # 4. Suggestion Modification Rate
        # Measures percentage of reviewed suggestions that needed human revision or rejection
        human_changes_needed = status_counts["edited"] + status_counts["rejected"]
        revision_rate = (
            (human_changes_needed / reviewed_suggestions * 100.0)
            if reviewed_suggestions > 0
            else 0.0
        )
        acceptance_rate = (
            (status_counts["approved"] / reviewed_suggestions * 100.0)
            if reviewed_suggestions > 0
            else 0.0
        )

        # 5. Estimated Time Saved Calculation
        # EXPLICIT MODEL ASSUMPTIONS:
        # - Baseline manual ticket triage without copilot: 12 minutes (reading, searching runbooks, drafting response).
        # - Fully approved suggestion (zero changes): Saves an estimated 8 minutes (analyst only verifies and confirms).
        # - Edited suggestion: Saves an estimated 4 minutes (analyst modifies drafted steps but keeps retrieved references).
        # - Rejected / unreviewed suggestion: Saves 0 minutes.
        TIME_SAVED_APPROVED_MINS = 8.0
        TIME_SAVED_EDITED_MINS = 4.0

        est_minutes_saved = (
            (status_counts["approved"] * TIME_SAVED_APPROVED_MINS)
            + (status_counts["edited"] * TIME_SAVED_EDITED_MINS)
        )
        est_hours_saved = est_minutes_saved / 60.0

        report_lines = [
            "=" * 70,
            "ENTERPRISE SUPPORT COPILOT: OPERATIONAL WORKFLOW & KPI REPORT",
            "=" * 70,
            f"Database Source:         backend/data/copilot.db",
            f"Total System Tickets:    {total_tickets}",
            f"Total Predictions Made:  {total_predictions}",
            f"Total Suggestions Made:  {total_suggestions}",
            f"Total Verified Feedback: {total_feedback}",
            "-" * 70,
            "1. SUGGESTION STATUS & COPILOT ADOPTION",
            f"   Total Generated:           {total_suggestions}",
            f"   Awaiting Human Review:     {status_counts['pending']} ({status_counts['pending']/total_suggestions*100:.1f}%)" if total_suggestions else "   Awaiting Human Review:     0",
            f"   Approved (Accepted As-Is): {status_counts['approved']} ({status_counts['approved']/total_suggestions*100:.1f}%)" if total_suggestions else "   Approved (Accepted As-Is): 0",
            f"   Edited by Analyst:         {status_counts['edited']} ({status_counts['edited']/total_suggestions*100:.1f}%)" if total_suggestions else "   Edited by Analyst:         0",
            f"   Rejected by Analyst:       {status_counts['rejected']} ({status_counts['rejected']/total_suggestions*100:.1f}%)" if total_suggestions else "   Rejected by Analyst:       0",
            f"   Superseded (Regenerated):  {status_counts['superseded']}",
            f"   Analyst Acceptance Rate:   {acceptance_rate:5.1f}% (of {reviewed_suggestions} reviewed)",
            f"   Analyst Revision Rate:     {revision_rate:5.1f}% (needed edit or rejection)",
            "-" * 70,
            "2. CLASSIFIER HUMAN-IN-THE-LOOP ACCURACY",
            f"   Confirmed Correct:         {correct_feedback} tickets ({human_verified_accuracy:5.1f}%)",
            f"   Required Category Change:  {corrected_feedback} tickets ({correction_rate:5.1f}%)",
            f"   New Trainable Feedback:    {total_feedback} samples recorded for retraining",
            "-" * 70,
            "3. ESTIMATED TIME SAVED (PROTOTYPE METRIC)",
            f"   STATED ASSUMPTIONS:",
            f"     - Approved suggestion saves ~{TIME_SAVED_APPROVED_MINS:.0f} mins (runbook lookup + response draft).",
            f"     - Edited suggestion saves ~{TIME_SAVED_EDITED_MINS:.0f} mins (groundwork laid, minor tweak).",
            f"     - Rejected/Pending saves 0 mins.",
            f"   Estimated Total Minutes:   {est_minutes_saved:.1f} minutes",
            f"   Estimated Total Hours:     {est_hours_saved:.2f} hours of Tier-1 engineer capacity",
            "=" * 70,
            "DISCLAIMER: Operational KPIs derived from synthetic prototype database activity.",
            "=" * 70,
        ]

        report_text = "\n".join(report_lines)
        print("\n" + report_text + "\n")

        report_file = os.path.join(reports_dir, "workflow_report.txt")
        with open(report_file, "w", encoding="utf-8") as f:
            f.write(report_text)
        print(f"[Output] Report saved to {report_file}")

        return {
            "total_tickets": total_tickets,
            "total_suggestions": total_suggestions,
            "status_counts": status_counts,
            "human_verified_accuracy": human_verified_accuracy,
            "est_hours_saved": est_hours_saved,
        }

    finally:
        db.close()


def main() -> None:
    generate_workflow_report()


if __name__ == "__main__":
    main()
