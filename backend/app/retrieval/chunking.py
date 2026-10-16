"""Text chunking utilities implementing paragraph-sentence splitting with word-boundary overlaps."""

import re
from typing import List


def split_into_semantic_units(text: str, max_chars: int = 800) -> List[str]:
    """Break text into paragraphs, splitting large paragraphs into sentences if needed."""
    normalized = text.replace("\r\n", "\n").strip()
    if not normalized:
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", normalized) if p.strip()]
    units: List[str] = []

    for para in paragraphs:
        if len(para) <= max_chars:
            units.append(para)
        else:
            # Split paragraph into sentences on period, exclamation, question mark
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
            for sentence in sentences:
                if len(sentence) <= max_chars:
                    units.append(sentence)
                else:
                    # Fallback for ultra-long sentences without punctuation: split on whitespace
                    words = sentence.split()
                    buf: List[str] = []
                    curr_len = 0
                    for w in words:
                        if curr_len + len(w) + 1 > max_chars and buf:
                            units.append(" ".join(buf))
                            buf = [w]
                            curr_len = len(w)
                        else:
                            buf.append(w)
                            curr_len += len(w) + 1
                    if buf:
                        units.append(" ".join(buf))

    return units


def get_word_boundary_overlap(chunk_text: str, overlap_chars: int = 150) -> str:
    """Extract an overlap substring from the end of chunk_text aligned to a word boundary."""
    if len(chunk_text) <= overlap_chars:
        return ""

    raw_tail = chunk_text[-overlap_chars:].strip()
    # Find the first whitespace character in the tail to avoid cutting words in half
    space_pos = raw_tail.find(" ")
    if space_pos != -1 and space_pos < len(raw_tail) - 1:
        clean_overlap = raw_tail[space_pos + 1 :].strip()
        return clean_overlap
    return raw_tail


def chunk_text(
    text: str,
    max_chars: int = 800,
    overlap_chars: int = 150,
) -> List[str]:
    """Chunk input text into bounded segments with word-boundary overlaps.

    Args:
        text: Raw document text to chunk.
        max_chars: Maximum character length for any single chunk (default: 800).
        overlap_chars: Target character length for inter-chunk overlap (default: 150).

    Returns:
        List of non-empty chunk strings.
    """
    clean_text = text.replace("\r\n", "\n").strip()
    if not clean_text:
        return []

    if len(clean_text) <= max_chars:
        return [clean_text]

    units = split_into_semantic_units(clean_text, max_chars=max_chars)
    if not units:
        return []

    chunks: List[str] = []
    current_parts: List[str] = []
    current_length = 0

    for unit in units:
        unit_len = len(unit)
        separator_len = 2 if current_parts else 0  # "\n\n" between paragraph units

        if current_length + separator_len + unit_len <= max_chars:
            current_parts.append(unit)
            current_length += separator_len + unit_len
        else:
            if current_parts:
                completed_chunk = "\n\n".join(current_parts).strip()
                chunks.append(completed_chunk)

                # Compute word-boundary overlap
                overlap = get_word_boundary_overlap(completed_chunk, overlap_chars=overlap_chars)
                if overlap:
                    current_parts = [overlap, unit]
                    current_length = len(overlap) + 2 + unit_len
                else:
                    current_parts = [unit]
                    current_length = unit_len
            else:
                # Single unit was exactly or nearly max_chars
                chunks.append(unit)
                current_parts = []
                current_length = 0

    if current_parts:
        final_chunk = "\n\n".join(current_parts).strip()
        if final_chunk and (not chunks or final_chunk != chunks[-1]):
            chunks.append(final_chunk)

    return chunks
