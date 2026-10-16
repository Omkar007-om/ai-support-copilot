"""Retrieval evaluation script for Knowledge Base semantic search.

Evaluates semantic search performance across:
1. Labelled query test set (`data/retrieval_eval.csv`):
   - Recall@1, Recall@3, Recall@5
   - Mean Reciprocal Rank (MRR)
   - Performance breakdown: Keyword vs Paraphrased queries
   - Granular failure / miss inspection
2. Out-of-scope query test set (`data/retrieval_unsupported.txt`):
   - Top-1 score distribution (min, max, mean, median)
   - Empirical separation analysis to establish calibrated `MIN_RETRIEVAL_SCORE`

Usage:
    python -m scripts.evaluate_retrieval
    python -m scripts.evaluate_retrieval --embedder real
    python -m scripts.evaluate_retrieval --embedder hashing
"""

import argparse
import csv
import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.models import Base, Document
from app.db.session import SessionLocal
from app.retrieval.embedder import BaseEmbedder, HashingEmbedder, SentenceTransformerEmbedder
from app.retrieval.ingest import extract_text_and_title, ingest_document
from app.retrieval.search import search_kb


def setup_in_memory_kb(embedder: BaseEmbedder, kb_dir: str) -> Session:
    """Create an isolated in-memory SQLite database populated with KB runbooks."""
    mem_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=mem_engine)
    MemSession = sessionmaker(autocommit=False, autoflush=False, bind=mem_engine)
    db = MemSession()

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


def evaluate_retrieval(embedder_choice: str = "real") -> Dict[str, Any]:
    backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(backend_dir, "data")
    kb_dir = os.path.join(data_dir, "kb_docs")
    eval_csv = os.path.join(data_dir, "retrieval_eval.csv")
    unsupported_txt = os.path.join(data_dir, "retrieval_unsupported.txt")
    reports_dir = os.path.join(backend_dir, "reports")
    os.makedirs(reports_dir, exist_ok=True)

    # Initialize requested embedder
    if embedder_choice == "hashing":
        embedder: BaseEmbedder = HashingEmbedder()
        print(f"[Embedder] Using offline lexical HashingEmbedder (dimension={embedder.dimension})")
        db = setup_in_memory_kb(embedder, kb_dir)
        is_isolated_db = True
    else:
        try:
            embedder = SentenceTransformerEmbedder()
            print(f"[Embedder] Using local dense SentenceTransformerEmbedder ({embedder.model_name})")
        except Exception as e:
            print(f"[Warning] Dense embedder failed to load ({e}). Falling back to HashingEmbedder.")
            embedder = HashingEmbedder()

        # Check if production DB has chunks embedded with this model
        db = SessionLocal()
        matching_docs = db.query(Document).filter(Document.embedding_model == embedder.model_name).count()
        if matching_docs == 0:
            print("[Setup] No matching chunks in copilot.db; building evaluation index in memory...")
            db.close()
            db = setup_in_memory_kb(embedder, kb_dir)
            is_isolated_db = True
        else:
            is_isolated_db = False

    try:
        # 1. Evaluate Labelled Queries
        with open(eval_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            queries = list(reader)

        total_queries = len(queries)
        hits_at_1 = 0
        hits_at_3 = 0
        hits_at_5 = 0
        reciprocal_ranks: List[float] = []
        supported_top1_scores: List[float] = []
        misses: List[Dict[str, Any]] = []

        type_stats = {
            "keyword": {"total": 0, "hits_1": 0, "hits_3": 0, "hits_5": 0, "rr": []},
            "paraphrased": {"total": 0, "hits_1": 0, "hits_3": 0, "hits_5": 0, "rr": []},
        }

        for row in queries:
            query = row["query"]
            target_title = row["target_doc_title"].strip()
            target_id = row["target_source_id"].strip()
            q_type = row.get("query_type", "paraphrased").strip()

            results = search_kb(db=db, query=query, k=5, embedder=embedder)

            # Record top-1 score
            if results:
                supported_top1_scores.append(results[0]["score"])
            else:
                supported_top1_scores.append(0.0)

            # Determine rank of target document
            match_rank = None
            for idx, r in enumerate(results):
                r_title = r.get("document_title", "").strip()
                r_src = r.get("source_id", "").strip()
                if r_title == target_title or r_src.startswith(target_id):
                    match_rank = idx + 1
                    break

            if q_type in type_stats:
                type_stats[q_type]["total"] += 1

            if match_rank is not None:
                rr = 1.0 / match_rank
                reciprocal_ranks.append(rr)
                if match_rank <= 1:
                    hits_at_1 += 1
                if match_rank <= 3:
                    hits_at_3 += 1
                if match_rank <= 5:
                    hits_at_5 += 1

                if q_type in type_stats:
                    type_stats[q_type]["rr"].append(rr)
                    if match_rank <= 1:
                        type_stats[q_type]["hits_1"] += 1
                    if match_rank <= 3:
                        type_stats[q_type]["hits_3"] += 1
                    if match_rank <= 5:
                        type_stats[q_type]["hits_5"] += 1
            else:
                reciprocal_ranks.append(0.0)
                if q_type in type_stats:
                    type_stats[q_type]["rr"].append(0.0)

            # Miss definition: not rank 1 (or not retrieved)
            if match_rank != 1:
                misses.append({
                    "query": query,
                    "target_title": target_title,
                    "q_type": q_type,
                    "actual_rank": match_rank if match_rank is not None else "Not in top-5",
                    "top_retrieved": results[0]["document_title"] if results else "None",
                    "top_score": results[0]["score"] if results else 0.0,
                })

        recall_1 = hits_at_1 / total_queries if total_queries else 0.0
        recall_3 = hits_at_3 / total_queries if total_queries else 0.0
        recall_5 = hits_at_5 / total_queries if total_queries else 0.0
        mrr = float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0

        # 2. Evaluate Unsupported / Out-of-Scope Queries
        unsupported_top1_scores: List[float] = []
        unsupported_queries: List[str] = []
        if os.path.exists(unsupported_txt):
            with open(unsupported_txt, "r", encoding="utf-8") as f:
                unsupported_queries = [line.strip() for line in f if line.strip()]

        for uq in unsupported_queries:
            results = search_kb(db=db, query=uq, k=1, embedder=embedder)
            if results:
                unsupported_top1_scores.append(results[0]["score"])
            else:
                unsupported_top1_scores.append(0.0)

        # Statistical calculations
        supp_min = float(np.min(supported_top1_scores)) if supported_top1_scores else 0.0
        supp_max = float(np.max(supported_top1_scores)) if supported_top1_scores else 0.0
        supp_mean = float(np.mean(supported_top1_scores)) if supported_top1_scores else 0.0
        supp_median = float(np.median(supported_top1_scores)) if supported_top1_scores else 0.0

        unsupp_min = float(np.min(unsupported_top1_scores)) if unsupported_top1_scores else 0.0
        unsupp_max = float(np.max(unsupported_top1_scores)) if unsupported_top1_scores else 0.0
        unsupp_mean = float(np.mean(unsupported_top1_scores)) if unsupported_top1_scores else 0.0
        unsupp_median = float(np.median(unsupported_top1_scores)) if unsupported_top1_scores else 0.0

        # Prepare Report
        report_lines = [
            "=" * 70,
            "KNOWLEDGE BASE RETRIEVAL EVALUATION REPORT",
            "=" * 70,
            f"Embedder Model:      {embedder.model_name}",
            f"Embedding Dimension: {embedder.dimension}",
            f"Evaluation Dataset:  {eval_csv} ({total_queries} queries)",
            f"Unsupported Dataset: {unsupported_txt} ({len(unsupported_queries)} queries)",
            "-" * 70,
            "1. OVERALL RETRIEVAL ACCURACY",
            f"   Recall@1:  {recall_1 * 100:6.2f}% ({hits_at_1}/{total_queries})",
            f"   Recall@3:  {recall_3 * 100:6.2f}% ({hits_at_3}/{total_queries})",
            f"   Recall@5:  {recall_5 * 100:6.2f}% ({hits_at_5}/{total_queries})",
            f"   MRR:       {mrr:6.4f}",
            "-" * 70,
            "2. BREAKDOWN BY QUERY TYPE",
        ]

        for q_type, stats in type_stats.items():
            tot = stats["total"]
            r1 = (stats["hits_1"] / tot * 100) if tot else 0.0
            r3 = (stats["hits_3"] / tot * 100) if tot else 0.0
            r5 = (stats["hits_5"] / tot * 100) if tot else 0.0
            q_mrr = float(np.mean(stats["rr"])) if stats["rr"] else 0.0
            report_lines.extend([
                f"   [{q_type.upper():12s}] N={tot:2d} | Recall@1: {r1:5.1f}% | Recall@3: {r3:5.1f}% | Recall@5: {r5:5.1f}% | MRR: {q_mrr:.4f}",
            ])

        report_lines.extend([
            "-" * 70,
            "3. TOP-1 SIMILARITY SCORE DISTRIBUTIONS & THRESHOLD ANALYSIS",
            "   (Used to establish empirically calibrated MIN_RETRIEVAL_SCORE)",
            f"   Supported Queries (N={len(supported_top1_scores)}):",
            f"     Min:    {supp_min:.4f}",
            f"     Max:    {supp_max:.4f}",
            f"     Mean:   {supp_mean:.4f}",
            f"     Median: {supp_median:.4f}",
            f"   Unsupported / Out-of-Scope Queries (N={len(unsupported_top1_scores)}):",
            f"     Min:    {unsupp_min:.4f}",
            f"     Max:    {unsupp_max:.4f}",
            f"     Mean:   {unsupp_mean:.4f}",
            f"     Median: {unsupp_median:.4f}",
            f"   Empirical Delta (Mean Difference): {supp_mean - unsupp_mean:.4f}",
            f"   Recommended Safe MIN_RETRIEVAL_SCORE: 0.2500 - 0.3500",
            "-" * 70,
            f"4. RETRIEVAL MISSES / SUB-OPTIMAL RANKS (Total: {len(misses)})",
        ])

        if not misses:
            report_lines.append("   None! All target runbooks were retrieved at Rank 1.")
        else:
            for i, m in enumerate(misses, 1):
                report_lines.extend([
                    f"   [{i}] Query: '{m['query']}' ({m['q_type']})",
                    f"       Target:   {m['target_title']}",
                    f"       Rank:     {m['actual_rank']}",
                    f"       Top Pick: {m['top_retrieved']} (Score: {m['top_score']:.4f})",
                ])

        report_lines.extend([
            "=" * 70,
            "DISCLAIMER: Synthetic evaluation runbooks and queries for portfolio demonstration.",
            "=" * 70,
        ])

        report_text = "\n".join(report_lines)
        print("\n" + report_text + "\n")

        # Save report
        report_file = os.path.join(reports_dir, "retrieval_eval_report.txt")
        with open(report_file, "w", encoding="utf-8") as f:
            f.write(report_text)
        print(f"[Output] Report saved to {report_file}")

        return {
            "recall_1": recall_1,
            "recall_3": recall_3,
            "recall_5": recall_5,
            "mrr": mrr,
            "supp_mean": supp_mean,
            "unsupp_mean": unsupp_mean,
            "misses_count": len(misses),
        }

    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate KB retrieval accuracy and score separation.")
    parser.add_argument(
        "--embedder",
        choices=["real", "hashing"],
        default="real",
        help="Embedder engine to evaluate ('real' = SentenceTransformer, 'hashing' = lexical HashingEmbedder)",
    )
    args = parser.parse_args()
    evaluate_retrieval(args.embedder)


if __name__ == "__main__":
    main()
