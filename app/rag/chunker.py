"""RAG chunker — splits DocumentRecords into fixed-size overlapping chunks.

Chunk size : 1000 characters (default)
Overlap    : 200  characters (default)

Why these values
----------------
1000-char chunks sit comfortably inside typical embedding model input limits
(most cap at ~512 tokens ≈ 2000 chars).  200-char overlap (20%) ensures
that a sentence or fact split across a boundary appears in full in at least
one chunk, preventing retrieval gaps at seam edges.

The algorithm is purely character-based — no word or sentence boundary
detection.  This keeps behaviour predictable and deterministic.  Downstream
retrieval quality is more sensitive to embedding model choice than to whether
chunks break mid-word.

Each ChunkRecord carries the full source metadata from DocumentRecord so
that a retrieved chunk can always be traced back to its origin file without
any secondary lookup.
"""

from pathlib import Path
from typing import TypedDict

from rag.loader import DocumentRecord


# ── Return type ───────────────────────────────────────────────────────────────

class ChunkRecord(TypedDict):
    # Chunk-specific fields
    text:         str   # the chunk text (≤ chunk_size characters)
    chunk_index:  int   # 0-based position of this chunk within the document
    total_chunks: int   # total number of chunks produced from this document
    char_start:   int   # start offset in the original document text
    char_end:     int   # end offset in the original document text
    # Source metadata — copied from DocumentRecord
    file_path:     Path
    doc_type:      str
    filename:      str
    relative_path: str


# ── Core splitting logic ──────────────────────────────────────────────────────

def _split(text: str, chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    """Return a list of (start, end) character index pairs.

    Each window is chunk_size wide.  Consecutive windows advance by
    (chunk_size - overlap), so the tail of one window reappears at the
    head of the next.

    Edge cases
    ----------
    - text shorter than chunk_size → single chunk covering the whole text.
    - final chunk is whatever remains after the last full step, even if it is
      shorter than chunk_size.  It is never padded.
    """
    if not text:
        return []

    step = chunk_size - overlap
    spans: list[tuple[int, int]] = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        spans.append((start, end))
        if end == len(text):
            break
        start += step

    return spans


# ── Public API ────────────────────────────────────────────────────────────────

def chunk_documents(
    documents: list[DocumentRecord],
    chunk_size: int = 1000,
    overlap: int = 200,
) -> list[ChunkRecord]:
    """Split a list of DocumentRecords into overlapping text chunks.

    Parameters
    ----------
    documents  : list[DocumentRecord]
        Output of load_documents().
    chunk_size : int
        Maximum characters per chunk.  Default 1000.
    overlap    : int
        Characters shared between consecutive chunks.  Must be < chunk_size.
        Default 200.

    Returns
    -------
    list[ChunkRecord]
        All chunks for all documents in document order.  Each record contains
        the chunk text, its position within the source document, and the full
        source file metadata.

    Raises
    ------
    ValueError
        If overlap >= chunk_size (would produce infinite or backward windows).
    """
    if overlap >= chunk_size:
        raise ValueError(
            f"overlap ({overlap}) must be less than chunk_size ({chunk_size})."
        )

    chunks: list[ChunkRecord] = []

    for doc in documents:
        spans = _split(doc["text"], chunk_size, overlap)
        total = len(spans)

        for idx, (start, end) in enumerate(spans):
            chunks.append(
                ChunkRecord(
                    text=doc["text"][start:end],
                    chunk_index=idx,
                    total_chunks=total,
                    char_start=start,
                    char_end=end,
                    file_path=doc["file_path"],
                    doc_type=doc["doc_type"],
                    filename=doc["filename"],
                    relative_path=doc["relative_path"],
                )
            )

    return chunks
