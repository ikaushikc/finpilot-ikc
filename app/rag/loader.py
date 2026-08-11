"""RAG document loader.

Loads PDF, DOCX, TXT, and MD files from the knowledge/ directory tree
and returns structured records ready for chunking and embedding.

Architectural decisions
-----------------------
- Uses rglob so nested subdirectories (homeloan/, insurance/, etc.) are
  discovered without any configuration changes as new folders are added.
- Keeps one private loader function per format so each can be extended
  independently (e.g. extract tables from DOCX, extract metadata from PDF)
  without touching the shared dispatch logic.
- Skips individual bad files with warnings.warn() rather than raising, so a
  corrupted document never aborts the full load — callers always get the
  rest of the knowledge base.
- Returns a TypedDict (DocumentRecord) instead of a plain dict to make the
  contract explicit for downstream RAG steps (chunker, embedder, retriever).
"""

import warnings
from itertools import groupby
from pathlib import Path
from typing import TypedDict

import pdfplumber
from docx import Document as _DocxDocument

# ── Paths ──────────────────────────────────────────────────────────────────────

# app/rag/loader.py → app/rag/ → app/ → project root → knowledge/
KNOWLEDGE_DIR = Path(__file__).parent.parent.parent / "knowledge"

_SUPPORTED_SUFFIXES = {".pdf", ".docx", ".txt", ".md"}


# ── Return type ────────────────────────────────────────────────────────────────

class DocumentRecord(TypedDict):
    text:          str    # full extracted text content
    file_path:     Path   # absolute Path to the source file
    doc_type:      str    # "pdf" | "docx" | "txt" | "md"
    filename:      str    # e.g. "home_loan.pdf"
    relative_path: str    # e.g. "homeloan/home_loan.pdf" (relative to knowledge_dir)
    char_count:    int    # len(text) — useful for debugging sparse extractions


# ── Per-format loaders ─────────────────────────────────────────────────────────

def _load_pdf(path: Path) -> str:
    """Extract text from every page via pdfplumber.

    Primary strategy: extract_words() — reassembles individual word tokens
    with explicit spaces, which handles PDFs that use character-level
    positioning (e.g. mortgage statements, bank forms) where extract_text()
    produces concatenated runs like 'DETACHANDRETURN'.

    Fallback: extract_text() — used when no word tokens are found (e.g. some
    scanned PDFs that have a sparse text layer).

    Pages are joined with a blank line to preserve paragraph boundaries.
    """
    pages: list[str] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            words = page.extract_words(x_tolerance=3, y_tolerance=3)
            if words:
                # Group word tokens by their vertical position to reconstruct lines
                words_sorted = sorted(words, key=lambda w: (round(w["top"], 1), w["x0"]))
                lines: list[str] = []
                for _, group in groupby(words_sorted, key=lambda w: round(w["top"], 1)):
                    lines.append(" ".join(w["text"] for w in group))
                pages.append("\n".join(lines))
            else:
                # Fallback for simple/scanned PDFs with no word token stream
                text = page.extract_text()
                if text and text.strip():
                    pages.append(text.strip())
    return "\n\n".join(pages)


def _load_docx(path: Path) -> str:
    """Extract paragraphs and table cells from a DOCX file.

    Processes body paragraphs first, then inline tables, so the logical
    reading order is maintained as closely as possible.
    """
    doc = _DocxDocument(path)
    parts: list[str] = []

    for para in doc.paragraphs:
        stripped = para.text.strip()
        if stripped:
            parts.append(stripped)

    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append("  |  ".join(cells))

    return "\n".join(parts)


def _load_text(path: Path) -> str:
    """Read plain text files (TXT and MD) as UTF-8, replacing bad bytes."""
    return path.read_text(encoding="utf-8", errors="replace")


# Dispatch table — maps file suffix to loader function
_LOADERS = {
    ".pdf":  _load_pdf,
    ".docx": _load_docx,
    ".txt":  _load_text,
    ".md":   _load_text,
}


# ── Public API ─────────────────────────────────────────────────────────────────

def load_single_file(path: Path) -> str:
    """Extract text from a single file and return it as a string.

    Raises
    ------
    ValueError  if the file suffix is not supported.
    Exception   (re-raised) if the loader itself fails.
    """
    suffix = path.suffix.lower()
    if suffix not in _SUPPORTED_SUFFIXES:
        raise ValueError(
            f"Unsupported file type '{suffix}'. "
            f"Supported: {', '.join(sorted(_SUPPORTED_SUFFIXES))}"
        )
    return _LOADERS[suffix](path)


def load_documents(knowledge_dir: Path = KNOWLEDGE_DIR) -> list[DocumentRecord]:
    """Load all supported documents from knowledge_dir, including subdirectories.

    Scans recursively for .pdf, .docx, .txt, and .md files.  Files that
    cannot be parsed are skipped with a warnings.warn() rather than raising,
    so one bad file never aborts the full load.

    Parameters
    ----------
    knowledge_dir : Path
        Root directory to scan. Defaults to the project-level knowledge/.

    Returns
    -------
    list[DocumentRecord]
        One record per successfully loaded document, sorted by relative path.
        Each record contains:
            text          — full extracted text string
            file_path     — absolute Path to the source file
            doc_type      — "pdf", "docx", "txt", or "md"
            filename      — bare filename (e.g. "home_loan.pdf")
            relative_path — path relative to knowledge_dir (e.g. "homeloan/home_loan.pdf")
            char_count    — character count of the extracted text
    """
    if not knowledge_dir.exists():
        warnings.warn(
            f"Knowledge directory not found: {knowledge_dir}",
            stacklevel=2,
        )
        return []

    documents: list[DocumentRecord] = []

    for path in sorted(knowledge_dir.rglob("*")):
        if not path.is_file():
            continue

        suffix = path.suffix.lower()
        if suffix not in _SUPPORTED_SUFFIXES:
            continue

        loader = _LOADERS[suffix]
        rel = path.relative_to(knowledge_dir)

        try:
            text = loader(path)
        except Exception as exc:
            warnings.warn(f"Load failed — {rel}: {exc}", stacklevel=2)
            continue

        if not text.strip():
            warnings.warn(f"Empty document skipped — {rel}", stacklevel=2)
            continue

        documents.append(
            DocumentRecord(
                text=text,
                file_path=path,
                doc_type=suffix.lstrip("."),
                filename=path.name,
                relative_path=str(rel),
                char_count=len(text),
            )
        )

    return documents
