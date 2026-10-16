"""Server-side grounding verification, citation reconciliation, and destructive command filtering."""

import json
import re
from typing import Any, Dict, List, Set, Tuple

# Regex pattern matching dangerous, state-altering terminal and SQL operations
DESTRUCTIVE_PATTERN = re.compile(
    r"(?i)\b("
    r"rm\s+(-[a-z]*r[a-z]*f|-[a-z]*f[a-z]*r|\s*-rf|\s*-f\s*-r)"
    r"|drop\s+(table|database|schema|index)"
    r"|truncate\s+(table)?"
    r"|mkfs(\.[a-z0-9]+)?"
    r"|dd\s+if="
    r"|format\s+[a-z]:"
    r"|chmod\s+(-[a-z]*R|\s*-R)\s+777"
    r"|kill\s+-9\s+1"
    r"|shutdown\s+(-h|-r|now)"
    r"|init\s+0"
    r"|fdisk"
    r")\b"
)


def extract_json_block(text: str) -> str:
    """Robustly extract JSON substring enclosed within curly braces."""
    stripped = text.strip()
    if stripped.startswith("```json"):
        stripped = stripped[7:]
    elif stripped.startswith("```"):
        stripped = stripped[3:]
    if stripped.endswith("```"):
        stripped = stripped[:-3]

    stripped = stripped.strip()
    start_idx = stripped.find("{")
    end_idx = stripped.rfind("}")
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        return stripped[start_idx : end_idx + 1]
    return stripped


def validate_and_filter_suggestion(
    raw_response: str,
    allowed_source_ids: Set[str],
) -> Tuple[Dict[str, Any], int, int]:
    """Validate JSON output, purge hallucinated citations, and drop destructive commands.

    ARCHITECTURE & INTERVIEW NOTE:
    Citation reconciliation verifies *syntactic grounding*—that the model cited an ID
    that actually existed in the retrieved context. It does not prove philosophical semantic
    proof of the claim.
    We track both `dropped_destructive_steps_count` and `dropped_invalid_citations_count`
    and preserve them in the suggestion payload for evaluation and grading.

    Returns:
        (sanitized_content_dict, dropped_destructive_steps, dropped_invalid_citations)
    """
    json_str = extract_json_block(raw_response)
    try:
        data = json.loads(json_str)
    except Exception as exc:
        raise ValueError(f"Failed to parse LLM response as JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("LLM response root must be a JSON object.")

    summary = str(data.get("summary", "Summary unavailable.")).strip()
    category_explanation = str(data.get("category_explanation", "")).strip()
    suggested_response = str(data.get("suggested_response", "")).strip()
    evidence_sufficient = bool(data.get("evidence_sufficient", True))

    raw_steps = data.get("steps", [])
    if not isinstance(raw_steps, list):
        raw_steps = []

    valid_steps: List[Dict[str, Any]] = []
    dropped_destructive_steps = 0
    dropped_invalid_citations = 0

    for step in raw_steps:
        if not isinstance(step, dict):
            continue

        step_text = str(step.get("text", "")).strip()
        if not step_text:
            continue

        # 1. Destructive Command Filter
        if DESTRUCTIVE_PATTERN.search(step_text):
            dropped_destructive_steps += 1
            continue

        # 2. Citation Reconciliation
        raw_sources = step.get("sources", [])
        if not isinstance(raw_sources, list):
            raw_sources = [str(raw_sources)] if raw_sources else []

        reconciled_sources = [s for s in raw_sources if s in allowed_source_ids]
        invalid_count = len(raw_sources) - len(reconciled_sources)
        dropped_invalid_citations += invalid_count

        # Grounding Rule: A step MUST retain at least one verified citation
        if not reconciled_sources:
            continue

        valid_steps.append({
            "text": step_text,
            "sources": reconciled_sources,
        })

    # If all steps were dropped due to lack of citations or destructive patterns
    if not valid_steps:
        evidence_sufficient = False

    sanitized = {
        "summary": summary,
        "category_explanation": category_explanation,
        "steps": valid_steps,
        "suggested_response": suggested_response,
        "evidence_sufficient": evidence_sufficient,
        "dropped_destructive_steps_count": dropped_destructive_steps,
        "dropped_invalid_citations_count": dropped_invalid_citations,
    }

    return sanitized, dropped_destructive_steps, dropped_invalid_citations
