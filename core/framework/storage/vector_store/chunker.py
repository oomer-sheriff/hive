"""Text chunking utility for the vector store.

Splits large text into overlapping chunks so that each chunk fits
comfortably in an embedding model's context window while preserving
semantic continuity at boundaries via the overlap.
"""

from __future__ import annotations

import json


def chunk_text(
    text: str,
    chunk_size: int = 2000,
    overlap: int = 50,
) -> list[str]:
    """Split *text* into overlapping chunks of *chunk_size* characters.

    Args:
        text: Raw string to chunk. If valid JSON it is pretty-printed first
              so that structure is preserved across chunk boundaries.
        chunk_size: Maximum characters per chunk.
        overlap: Characters of overlap between consecutive chunks so
                 context is not lost at boundaries.

    Returns:
        List of non-empty chunk strings. Returns a single-element list
        when *text* is shorter than *chunk_size*.
    """
    # Pretty-print JSON so structure survives chunking.
    try:
        parsed = json.loads(text)
        text = json.dumps(parsed, indent=2, ensure_ascii=False)
    except (json.JSONDecodeError, TypeError, ValueError):
        pass  # Not JSON — chunk as-is

    if not text:
        return []

    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk:
            chunks.append(chunk)
        # Next chunk starts with `overlap` chars of the previous one.
        start = end - overlap
        if start >= len(text):
            break

    return chunks
