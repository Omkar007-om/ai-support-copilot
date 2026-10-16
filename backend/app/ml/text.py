"""Text preprocessing and serialization utilities for ticket classification."""

from typing import Optional


def build_ticket_text(title: str, description: str, error_message: Optional[str] = None) -> str:
    """Combine title, description, and optional error message into a single normalized text string.

    Args:
        title: Support ticket subject line.
        description: Primary ticket body text.
        error_message: Optional error message, stack trace, or terminal log.

    Returns:
        Unified text representation for vectorization.
    """
    clean_title = (title or "").strip()
    clean_desc = (description or "").strip()

    if not clean_title and not clean_desc:
        return ""

    parts = [clean_title]
    if clean_desc:
        parts.append(clean_desc)

    if error_message is not None and not isinstance(error_message, str):
        # Handle pandas NaN or non-string inputs safely
        try:
            import pandas as pd
            if pd.isna(error_message):
                error_message = None
            else:
                error_message = str(error_message)
        except Exception:
            error_message = None

    if error_message and isinstance(error_message, str):
        clean_err = error_message.strip()
        if clean_err and clean_err.lower() != "nan":
            parts.append(f"Error Log: {clean_err}")

    return "\n".join(parts)
