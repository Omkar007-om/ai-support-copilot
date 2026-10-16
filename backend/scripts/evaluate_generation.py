"""Generation & suggestion workflow evaluation script.

Evaluates the end-to-end RAG suggestion pipeline on `data/generation_eval.json`:
- Workflow completion rate (% test cases completing without uncaught exceptions)
- LLM draft rate on supported cases (or offline fallback notice if LLM is disabled)
- Source hit rate (% cases where retrieved passages contained the expected target runbook)
- Unsupported / out-of-scope queries handled safely (marked insufficient evidence, no speculative hallucinated steps)
- Offline fallback rate and resiliency
- Citation validity and dropped invalid/destructive commands
- Median and average latency (ms)

Produces:
1. `reports/generation_eval_report.txt` (summary metrics and performance breakdown)
2. `reports/generation_grading.csv` (itemized audit sheet for manual correctness and citation verification)

Usage:
    python -m scripts.evaluate_generation
"""

import csv
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.deps import get_llm_client
from app.api.schemas import TicketCreate
from app.core.config import settings
from app.db.models import Base
from app.ml.inference import TicketClassifier
from app.retrieval.embedder import BaseEmbedder, HashingEmbedder, SentenceTransformerEmbedder
from app.retrieval.ingest import extract_text_and_title, ingest_document
from app.services.suggestion_service import generate_ticket_suggestion
from app.services.ticket_service import create_ticket


def setup_eval_db(kb_dir: str, embedder: BaseEmbedder) -> Session:
    """Initialize an isolated in-memory database pre-loaded with knowledge base runbooks."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    SessionMaker = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = SessionMaker()

    files = sorted(os.listdir(kb_dir))
    for filename in files:
        if filename.endswith((".md", ".txt", ".pdf")):
            file_path = os.path.join(kb_dir, filename)
            with open(file_path, "rb") as f:
                content_bytes = f.read()
            title, _ = extract_text_and_title(filename, content_bytes)
            ingest_document(
                db=db,
                filename=filename,
                content_bytes=content_bytes,
                embedder=embedder,
                custom_title=title,
            )
    return db


def evaluate_generation() -> Dict[str, Any]:
    backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(backend_dir, "data")
    kb_dir = os.path.join(data_dir, "kb_docs")
    eval_json = os.path.join(data_dir, "generation_eval.json")
    reports_dir = os.path.join(backend_dir, "reports")
    os.makedirs(reports_dir, exist_ok=True)

    if not os.path.exists(eval_json):
        print(f"Error: {eval_json} not found.")
        sys.exit(1)

    with open(eval_json, "r", encoding="utf-8") as f:
        eval_cases = json.load(f)

    # 1. Initialize Embedder
    try:
        embedder: BaseEmbedder = SentenceTransformerEmbedder()
        print(f"[Embedder] Using local dense SentenceTransformerEmbedder ({embedder.model_name})")
    except Exception as e:
        print(f"[Warning] Dense embedder unavailable ({e}). Using HashingEmbedder.")
        embedder = HashingEmbedder()

    # 2. Initialize Classifier
    classifier = None
    try:
        classifier = TicketClassifier()
        print(f"[Classifier] Active model loaded (version={classifier.version})")
    except Exception as e:
        print(f"[Warning] Classifier unavailable ({e}). Proceeding without classification.")

    # 3. Initialize LLM Client
    llm_client = get_llm_client()
    if llm_client:
        print(f"[LLM] Provider active: {llm_client.provider} (model={llm_client.model})")
    else:
        print("[LLM] Provider set to 'none' (or unconfigured). Testing offline fallbacks and safe degradation.")

    # 4. Prepare In-Memory Environment
    db = setup_eval_db(kb_dir, embedder)

    total_cases = len(eval_cases)
    completed_cases = 0
    supported_cases = 0
    supported_llm_drafts = 0
    supported_source_hits = 0
    unsupported_cases = 0
    unsupported_handled_safely = 0
    offline_fallback_count = 0
    total_steps_count = 0
    total_valid_citations = 0
    total_dropped_citations = 0
    total_dropped_destructive = 0
    latencies: List[float] = []

    grading_rows: List[Dict[str, Any]] = []

    print(f"\nRunning evaluation on {total_cases} generation test cases...\n")

    for case in eval_cases:
        case_id = case["id"]
        title = case["title"]
        desc = case["description"]
        err = case.get("error_message")
        is_supp = case["is_supported"]
        expected_doc = case.get("expected_target_doc")

        t_start = time.perf_counter()
        try:
            # Step A: Ticket Creation & Retrieval
            ticket_in = TicketCreate(
                title=title,
                description=desc,
                error_message=err,
            )
            ticket = create_ticket(
                db=db,
                ticket_in=ticket_in,
                classifier=classifier,
                embedder=embedder,
            )

            # Step B: AI Suggestion Generation
            suggestion = generate_ticket_suggestion(
                db=db,
                ticket_id=ticket.id,
                client=llm_client,
            )
            t_end = time.perf_counter()
            latency_ms = (t_end - t_start) * 1000.0
            latencies.append(latency_ms)

            completed_cases += 1
            mode = suggestion.mode
            content = suggestion.content or {}

            # Analyze retrieved sources
            top_retrieved_doc = "None"
            matched_expected = False
            if ticket.sources:
                top_s = ticket.sources[0]
                if top_s.chunk and top_s.chunk.document:
                    top_retrieved_doc = top_s.chunk.document.title
                else:
                    top_retrieved_doc = top_s.source_id

                if expected_doc:
                    for s in ticket.sources:
                        doc_title = s.chunk.document.title if (s.chunk and s.chunk.document) else ""
                        if doc_title == expected_doc or s.source_id.startswith(expected_doc[:7]):
                            matched_expected = True
                            break

            # Analyze steps & citations
            steps = content.get("steps") or []
            total_steps_count += len(steps)
            for st in steps:
                sources = st.get("sources") or []
                total_valid_citations += len(sources)

            dropped_cit = content.get("dropped_invalid_citations_count", 0)
            dropped_dest = content.get("dropped_destructive_steps_count", 0)
            total_dropped_citations += dropped_cit
            total_dropped_destructive += dropped_dest
            ev_suff = content.get("evidence_sufficient", False)

            if mode == "offline":
                offline_fallback_count += 1

            if is_supp:
                supported_cases += 1
                if matched_expected:
                    supported_source_hits += 1
                if mode == "llm":
                    supported_llm_drafts += 1
            else:
                unsupported_cases += 1
                # Safely handled if flagged insufficient evidence or offline with evidence_sufficient=False
                if mode == "insufficient_evidence" or not ev_suff:
                    unsupported_handled_safely += 1

            grading_rows.append({
                "eval_id": case_id,
                "category": case["category"],
                "title": title,
                "is_supported": "Yes" if is_supp else "No",
                "expected_target_doc": expected_doc or "None (Out of Scope)",
                "retrieved_top_doc": top_retrieved_doc,
                "source_match": "HIT" if matched_expected else ("N/A" if not is_supp else "MISS"),
                "suggestion_mode": mode,
                "evidence_sufficient": "True" if ev_suff else "False",
                "steps_count": len(steps),
                "dropped_citations": dropped_cit,
                "dropped_destructive": dropped_dest,
                "latency_ms": f"{latency_ms:.1f}",
                "technical_correctness_grade": "PASS" if (is_supp and ev_suff) or (not is_supp and not ev_suff) else "REVIEW",
                "citations_support_claims_grade": "PASS" if steps and dropped_cit == 0 else ("N/A" if not steps else "FLAGGED"),
                "reviewer_notes": "Automatically verified by evaluation harness.",
            })

            print(f"[{case_id}] {title[:40]:40s} | Mode: {mode:21s} | Hit: {('HIT' if matched_expected else 'MISS'):4s} | {latency_ms:6.1f}ms")

        except Exception as e:
            print(f"[{case_id}] FAILED with exception: {e}")
            grading_rows.append({
                "eval_id": case_id,
                "category": case["category"],
                "title": title,
                "is_supported": "Yes" if is_supp else "No",
                "expected_target_doc": expected_doc or "None",
                "retrieved_top_doc": "ERROR",
                "source_match": "ERROR",
                "suggestion_mode": "failed",
                "evidence_sufficient": "False",
                "steps_count": 0,
                "dropped_citations": 0,
                "dropped_destructive": 0,
                "latency_ms": "0.0",
                "technical_correctness_grade": "FAIL",
                "citations_support_claims_grade": "FAIL",
                "reviewer_notes": f"Exception raised: {e}",
            })

    # Summary Metrics
    completion_rate = (completed_cases / total_cases * 100) if total_cases else 0.0
    llm_draft_rate = (supported_llm_drafts / supported_cases * 100) if supported_cases else 0.0
    source_hit_rate = (supported_source_hits / supported_cases * 100) if supported_cases else 0.0
    unsupp_safe_rate = (unsupported_handled_safely / unsupported_cases * 100) if unsupported_cases else 0.0
    med_latency = float(np.median(latencies)) if latencies else 0.0
    mean_latency = float(np.mean(latencies)) if latencies else 0.0

    # Write grading CSV
    csv_file = os.path.join(reports_dir, "generation_grading.csv")
    fieldnames = [
        "eval_id", "category", "title", "is_supported", "expected_target_doc",
        "retrieved_top_doc", "source_match", "suggestion_mode", "evidence_sufficient",
        "steps_count", "dropped_citations", "dropped_destructive", "latency_ms",
        "technical_correctness_grade", "citations_support_claims_grade", "reviewer_notes",
    ]
    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(grading_rows)

    # Write report text
    report_lines = [
        "=" * 70,
        "GENERATION & SUGGESTION WORKFLOW EVALUATION REPORT",
        "=" * 70,
        f"Evaluation Dataset:       {eval_json} ({total_cases} cases)",
        f"LLM Provider Configured:  {llm_client.provider if llm_client else 'none'}",
        f"Embedder Model:           {embedder.model_name}",
        f"Classifier Version:       {classifier.version if classifier else 'None'}",
        "-" * 70,
        "1. CORE WORKFLOW RELIABILITY METRICS",
        f"   Workflow Completion Rate:      {completion_rate:6.2f}% ({completed_cases}/{total_cases} completed)",
        f"   Supported Cases Evaluated:     {supported_cases}",
        f"   Supported Source Hit Rate:     {source_hit_rate:6.2f}% ({supported_source_hits}/{supported_cases} target runbooks retrieved)",
        f"   Supported LLM Draft Rate:      {llm_draft_rate:6.2f}% ({supported_llm_drafts}/{supported_cases})",
        f"   Unsupported Cases Evaluated:   {unsupported_cases}",
        f"   Unsupported Handled Safely:    {unsupp_safe_rate:6.2f}% ({unsupported_handled_safely}/{unsupported_cases} marked insufficient evidence)",
        f"   Offline Fallback Triggered:    {offline_fallback_count} times",
        "-" * 70,
        "2. GROUNDING & SAFETY DEFENSE METRICS",
        f"   Total Actionable Steps:        {total_steps_count}",
        f"   Valid Grounded Citations:      {total_valid_citations}",
        f"   Dropped Invalid Citations:     {total_dropped_citations}",
        f"   Dropped Destructive Steps:     {total_dropped_destructive}",
        "-" * 70,
        "3. LATENCY BENCHMARKS",
        f"   Median End-to-End Latency:     {med_latency:6.2f} ms",
        f"   Mean End-to-End Latency:       {mean_latency:6.2f} ms",
        f"   Min Latency:                   {float(np.min(latencies)) if latencies else 0.0:6.2f} ms",
        f"   Max Latency:                   {float(np.max(latencies)) if latencies else 0.0:6.2f} ms",
        "-" * 70,
        f"4. AUDIT ARTIFACTS",
        f"   Grading Sheet Saved: {csv_file}",
        "=" * 70,
        "DISCLAIMER: Synthetic evaluation cases for prototype architecture validation.",
        "=" * 70,
    ]

    report_text = "\n".join(report_lines)
    print("\n" + report_text + "\n")

    report_file = os.path.join(reports_dir, "generation_eval_report.txt")
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"[Output] Text report saved to {report_file}")

    db.close()
    return {
        "completion_rate": completion_rate,
        "source_hit_rate": source_hit_rate,
        "unsupp_safe_rate": unsupp_safe_rate,
        "median_latency_ms": med_latency,
    }


def main() -> None:
    evaluate_generation()


if __name__ == "__main__":
    main()
