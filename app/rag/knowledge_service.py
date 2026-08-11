"""FinPilotAI — Knowledge Base ingestion service.

Ingestion pipeline (per document)
----------------------------------
    Upload bytes
      1  validate_upload()       extension, size
      2  hash_bytes()            SHA-256 dedup key
      3  is_document_indexed()   skip if already Indexed
      4  _save_upload()          persist to knowledge/<category>/
      5  load_single_file()      pdfplumber / python-docx / read_text
      6  content check           empty-text guard
      7  chunk_documents()       1000-char / 200-overlap windows
      8  build_vector_store()    sentence-transformers + ChromaDB upsert
      9  mark_document_status()  write Indexed record to SQLite

Every failure short-circuits to mark_document_status("Failed", ...) so the
dashboard always reflects the true state of every attempted ingestion.

Category routing
----------------
document_type controls which subfolder the file is saved to:
    "mortgage"   → knowledge/homeloan/
    "insurance"  → knowledge/insurance/
    "retirement" → knowledge/retirement/
    anything else→ knowledge/uploads/  (fallback)

Multi-user readiness
--------------------
All public functions accept an optional ``user_id: str | None = None``
parameter (unused in single-user mode).  To enable multi-user:

  Database:
    - Change UNIQUE(file_hash) → UNIQUE(user_id, file_hash) in knowledge_documents.
    - Add user_id column and pass it through all DB calls.

  Vector store:
    - Pass ``collection_name=f"finpilot_{user_id}"`` to build_vector_store /
      query_vector_store so each user gets an isolated ChromaDB collection.

  Service layer:
    - Replace ``_collection_name()`` stub below with the real logic once
      multi-user auth is wired up.

  UI:
    - Read user_id from st.session_state (set by the auth provider).
"""

import logging
import warnings
from pathlib import Path

from database import (
    calculate_file_hash,
    create_knowledge_documents_table,
    delete_document_record,
    hash_bytes,
    is_document_indexed,
    mark_document_status,
)
from rag.chunker import chunk_documents
from rag.loader import (
    KNOWLEDGE_DIR,
    DocumentRecord,
    _SUPPORTED_SUFFIXES,
    load_documents,
    load_single_file,
)
from rag.vector_store import build_vector_store, delete_document_chunks, reset_vector_store

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

_MAX_FILE_BYTES = 50 * 1024 * 1024   # 50 MB hard cap
_UPLOADS_DIR    = KNOWLEDGE_DIR / "uploads"

# Maps the UI category key to the on-disk subfolder.
CATEGORY_DIRS: dict[str, Path] = {
    "mortgage":   KNOWLEDGE_DIR / "homeloan",
    "insurance":  KNOWLEDGE_DIR / "insurance",
    "retirement": KNOWLEDGE_DIR / "retirement",
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _dest_dir_for(document_type: str) -> Path:
    """Return the destination directory for a given document category."""
    return CATEGORY_DIRS.get(document_type, _UPLOADS_DIR)


def _infer_category(relative_path: str) -> str:
    """Infer the document category from its path relative to knowledge/.

    Used by reindex_all() to backfill correct category names for files
    that were placed in subfolders manually rather than via the upload UI.
    """
    parts = Path(relative_path).parts
    folder = parts[0].lower() if parts else ""
    return {
        "homeloan":   "mortgage",
        "insurance":  "insurance",
        "retirement": "retirement",
    }.get(folder, "other")


# ── Multi-user stub ───────────────────────────────────────────────────────────

def _collection_name(user_id: str | None = None) -> str:
    """Return the ChromaDB collection name for this user scope.

    Single-user (now): always "finpilot_knowledge".
    Multi-user (future): return f"finpilot_knowledge_{user_id}".
    """
    return "finpilot_knowledge"


# ── Validation ────────────────────────────────────────────────────────────────

class ValidationError(Exception):
    """User-facing validation failure — message is safe to display in the UI."""


def validate_upload(filename: str, file_bytes: bytes) -> None:
    """Raise ValidationError with a user-facing message if the file is invalid.

    Checks: extension presence, supported type, non-zero size, size limit.
    Text-content validation (empty document) happens after extraction in
    ``ingest_document`` because reading the file is required to know if it
    has any usable text.
    """
    suffix = Path(filename).suffix.lower()

    if not suffix:
        raise ValidationError(
            "File has no extension. "
            "Only PDF, DOCX, TXT, and MD files are supported."
        )

    if suffix not in _SUPPORTED_SUFFIXES:
        ext_list = ", ".join(sorted(s.lstrip(".").upper() for s in _SUPPORTED_SUFFIXES))
        raise ValidationError(
            f"Only {ext_list} files are supported. "
            f"Received: '{suffix}'"
        )

    if len(file_bytes) == 0:
        raise ValidationError("The uploaded file is empty.")

    if len(file_bytes) > _MAX_FILE_BYTES:
        size_mb = len(file_bytes) / (1024 * 1024)
        raise ValidationError(
            f"File too large ({size_mb:.1f} MB). Maximum allowed size is 50 MB."
        )


# ── Storage ───────────────────────────────────────────────────────────────────

def _save_upload(filename: str, file_bytes: bytes, dest_dir: Path) -> Path:
    """Persist upload bytes to the given destination directory.

    If a file with the same name already exists it is overwritten — content
    deduplication is hash-based, not name-based, so this is safe.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / filename
    dest.write_bytes(file_bytes)
    return dest


# ── Ingestion pipeline ────────────────────────────────────────────────────────

def ingest_document(
    filename: str,
    file_bytes: bytes,
    document_type: str = "uploads",
    user_id: str | None = None,
) -> dict:
    """Run the full ingestion pipeline for a single uploaded document.

    Parameters
    ----------
    filename      : str    Original filename (used for type detection and display).
    file_bytes    : bytes  Raw file content from the Streamlit uploader.
    document_type : str    Category: "mortgage" | "insurance" | "retirement".
                           Controls which knowledge/ subfolder the file goes into.
                           Defaults to "uploads" (uncategorised fallback).
    user_id       : str | None   Reserved for multi-user; ignored in single-user mode.

    Returns
    -------
    dict
        status      "Indexed" | "Duplicate" | "Failed"
        chunk_count int    (0 for non-Indexed results)
        error       str | None
    """
    create_knowledge_documents_table()

    file_suffix = Path(filename).suffix.lower().lstrip(".")   # "pdf", "docx", …
    file_hash   = hash_bytes(file_bytes)

    # ── Step 1: Validate extension + size ─────────────────────────────────────
    try:
        validate_upload(filename, file_bytes)
    except ValidationError as exc:
        msg = str(exc)
        logger.warning("Validation failed | file=%s | %s", filename, msg)
        mark_document_status(filename, file_hash, document_type, "Failed", 0, msg)
        return {"status": "Failed", "chunk_count": 0, "error": msg}

    # ── Step 2: Duplicate check ────────────────────────────────────────────────
    if is_document_indexed(file_hash):
        logger.info("Duplicate detected | file=%s | hash=%.12s", filename, file_hash)
        mark_document_status(filename, file_hash, document_type, "Duplicate", 0)
        return {"status": "Duplicate", "chunk_count": 0, "error": None}

    # ── Step 3: Persist to category folder ────────────────────────────────────
    dest_dir  = _dest_dir_for(document_type)
    dest_path = _save_upload(filename, file_bytes, dest_dir)
    logger.info("Upload saved | file=%s | dest=%s", filename, dest_path)

    # ── Step 4: Extract text ───────────────────────────────────────────────────
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            text = load_single_file(dest_path)
    except Exception as exc:
        msg = "Document could not be processed."
        logger.error("Extraction failed | file=%s | error=%s", filename, exc)
        mark_document_status(filename, file_hash, document_type, "Failed", 0, msg)
        return {"status": "Failed", "chunk_count": 0, "error": msg}

    # ── Step 5: Content check ─────────────────────────────────────────────────
    if not text or not text.strip():
        msg = "No readable text was found."
        logger.warning("Empty content | file=%s", filename)
        mark_document_status(filename, file_hash, document_type, "Failed", 0, msg)
        return {"status": "Failed", "chunk_count": 0, "error": msg}

    # ── Step 6: Chunk ─────────────────────────────────────────────────────────
    rel = str(dest_path.relative_to(KNOWLEDGE_DIR))
    doc = DocumentRecord(
        text=text,
        file_path=dest_path,
        doc_type=file_suffix,
        filename=filename,
        relative_path=rel,
        char_count=len(text),
    )
    chunks = chunk_documents([doc])

    # ── Step 7: Embed + upsert to ChromaDB ────────────────────────────────────
    try:
        build_vector_store(chunks)
    except Exception as exc:
        msg = "Embedding failed — ensure the sentence-transformers model is available."
        logger.error("Embedding failed | file=%s | error=%s", filename, exc)
        mark_document_status(filename, file_hash, document_type, "Failed", 0, msg)
        return {"status": "Failed", "chunk_count": 0, "error": msg}

    # ── Step 8: Record success ─────────────────────────────────────────────────
    chunk_count = len(chunks)
    mark_document_status(filename, file_hash, document_type, "Indexed", chunk_count)
    logger.info("Indexed | file=%s | category=%s | chunks=%d", filename, document_type, chunk_count)
    return {"status": "Indexed", "chunk_count": chunk_count, "error": None}


# ── Reindex pipeline ──────────────────────────────────────────────────────────

def reindex_all(user_id: str | None = None) -> list[dict]:
    """Clear ChromaDB and re-embed every document in knowledge/.

    Discovers files via ``load_documents()`` (recursive scan of knowledge/)
    so manually placed files are picked up automatically — not just files
    uploaded through the UI.

    Category is inferred from the file's subfolder (homeloan/ → "mortgage",
    insurance/ → "insurance", retirement/ → "retirement", other → "other").

    Each file's DB record is created or updated on every reindex run so the
    dashboard always reflects the true chunk counts after re-embedding.

    Returns
    -------
    list[dict]  One entry per discovered document:
        filename      str
        status        "Indexed" | "Failed"
        document_type str
        chunk_count   int
        error         str | None
    """
    create_knowledge_documents_table()
    reset_vector_store()
    logger.info("Vector store cleared — beginning full reindex.")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        docs = load_documents()

    if not docs:
        logger.warning("No documents found in knowledge/ — nothing to reindex.")
        return []

    results = []
    for doc in docs:
        category = _infer_category(doc["relative_path"])
        try:
            chunks = chunk_documents([doc])
            build_vector_store(chunks)
            file_hash = calculate_file_hash(doc["file_path"])
            mark_document_status(
                doc["filename"],
                file_hash,
                category,
                "Indexed",
                len(chunks),
            )
            results.append({
                "filename":      doc["filename"],
                "status":        "Indexed",
                "document_type": category,
                "chunk_count":   len(chunks),
                "error":         None,
            })
            logger.info(
                "Reindexed | file=%s | category=%s | chunks=%d",
                doc["filename"], category, len(chunks),
            )
        except Exception as exc:
            err = str(exc)
            logger.error("Reindex failed | file=%s | error=%s", doc["filename"], exc)
            results.append({
                "filename":      doc["filename"],
                "status":        "Failed",
                "document_type": category,
                "chunk_count":   0,
                "error":         err,
            })

    total = sum(r["chunk_count"] for r in results)
    logger.info("Reindex complete | docs=%d | total_chunks=%d", len(results), total)
    return results


# ── Delete pipeline ───────────────────────────────────────────────────────────

def delete_document(
    filename: str,
    file_hash: str,
    document_type: str,
) -> dict:
    """Remove a document from disk, ChromaDB, and the database.

    Steps
    -----
    1. Delete file from knowledge/<category>/<filename> (silent if missing).
    2. Delete all matching chunks from ChromaDB by relative_path metadata.
    3. Delete the knowledge_documents record from SQLite.

    Returns
    -------
    dict
        deleted_file   bool   True if the physical file was found and removed.
        deleted_chunks int    Number of vector chunks removed from ChromaDB.
        error          None   Always None (exceptions are logged + raised).
    """
    # ── Step 1: Remove file from disk ─────────────────────────────────────────
    dest_dir  = _dest_dir_for(document_type)
    file_path = dest_dir / filename
    deleted_file = False

    if file_path.exists():
        file_path.unlink()
        deleted_file = True
        logger.info("Deleted file | path=%s", file_path)
    else:
        logger.warning(
            "File not found on disk — skipping unlink | path=%s", file_path
        )

    # ── Step 2: Remove chunks from ChromaDB ───────────────────────────────────
    # relative_path is stored with OS-native separators (same as ingest time).
    relative_path = str(Path(dest_dir.name) / filename)
    try:
        deleted_chunks = delete_document_chunks(relative_path)
        logger.info(
            "Deleted chunks | file=%s | relative_path=%s | count=%d",
            filename, relative_path, deleted_chunks,
        )
    except Exception as exc:
        logger.error("Chunk deletion failed | file=%s | error=%s", filename, exc)
        raise

    # ── Step 3: Remove database record ────────────────────────────────────────
    delete_document_record(file_hash)
    logger.info("Deleted DB record | file=%s | hash=%.12s", filename, file_hash)

    return {
        "deleted_file":   deleted_file,
        "deleted_chunks": deleted_chunks,
        "error":          None,
    }
