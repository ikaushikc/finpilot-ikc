"""RAG vector store — embeds ChunkRecords and persists to ChromaDB.

Embedding model : all-MiniLM-L6-v2  (384-dim, ~22 M params, ~80 MB download)
Vector DB       : ChromaDB persistent client
Persist path    : <project_root>/vector_db/
Collection name : finpilot_knowledge

The model is loaded once per process (module-level singleton) so repeated
calls to build/query don't pay the load cost twice.

Public API
----------
    build_vector_store(chunks)    -> int         upsert all chunks, return count
    query_vector_store(text, n)   -> list[dict]  semantic search, ordered by relevance
    vector_store_count()          -> int         chunks currently in collection
    reset_vector_store()          -> None        drop + recreate collection (full re-index)
"""

from pathlib import Path

import chromadb
import urllib3
from sentence_transformers import SentenceTransformer

from rag.chunker import ChunkRecord

# ── Paths & constants ──────────────────────────────────────────────────────────

# app/rag/vector_store.py → app/rag/ → app/ → FinPilotAI/ → vector_db/
VECTOR_DB_DIR   = Path(__file__).parent.parent.parent / "vector_db"
_COLLECTION_NAME = "finpilot_knowledge"
_MODEL_NAME      = "all-MiniLM-L6-v2"

_model: SentenceTransformer | None = None


# ── Internal helpers ───────────────────────────────────────────────────────────

def _disable_ssl_for_hf() -> None:
    """Allow model download through corporate HTTPS-intercepting proxies.

    Tries configure_http_backend first (huggingface_hub >= 0.20, scoped to HF
    requests only).  Falls back to patching requests.Session globally.
    """
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    try:
        import requests
        from huggingface_hub import configure_http_backend

        def _no_verify() -> requests.Session:
            s = requests.Session()
            s.verify = False
            return s

        configure_http_backend(backend_factory=_no_verify)
    except Exception:
        try:
            import requests
            _orig = requests.Session.__init__
            def _patched(self, *a, **kw):
                _orig(self, *a, **kw)
                self.verify = False
            requests.Session.__init__ = _patched
        except Exception:
            pass


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _disable_ssl_for_hf()
        _model = SentenceTransformer(_MODEL_NAME)
    return _model


def _get_client() -> chromadb.PersistentClient:
    VECTOR_DB_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(VECTOR_DB_DIR))


def _get_collection(client=None):
    if client is None:
        client = _get_client()
    return client.get_or_create_collection(name=_COLLECTION_NAME)


def _chunk_id(chunk: ChunkRecord) -> str:
    """Stable unique ID — path + index — so upsert is idempotent."""
    return f"{chunk['relative_path']}::{chunk['chunk_index']}"


# ── Public API ─────────────────────────────────────────────────────────────────

def build_vector_store(chunks: list[ChunkRecord], batch_size: int = 64) -> int:
    """Embed all chunks and upsert into the persistent ChromaDB collection.

    Safe to re-run: upsert updates existing entries and inserts new ones, so
    adding new documents to knowledge/ and re-running only indexes the diff.

    Parameters
    ----------
    chunks     : list[ChunkRecord]
        Output of chunk_documents().
    batch_size : int
        Chunks per encode/upsert call. 64 balances memory and throughput on
        typical developer hardware; lower it if you hit OOM on a small machine.

    Returns
    -------
    int   Number of chunks stored in this call.
    """
    if not chunks:
        return 0

    model      = _get_model()
    client     = _get_client()
    collection = _get_collection(client)
    total      = 0

    for i in range(0, len(chunks), batch_size):
        batch      = chunks[i : i + batch_size]
        texts      = [c["text"] for c in batch]
        embeddings = model.encode(texts, show_progress_bar=False).tolist()

        collection.upsert(
            ids        = [_chunk_id(c) for c in batch],
            embeddings = embeddings,
            documents  = texts,
            metadatas  = [
                {
                    "filename":      c["filename"],
                    "relative_path": c["relative_path"],
                    "doc_type":      c["doc_type"],
                    "chunk_index":   c["chunk_index"],
                    "total_chunks":  c["total_chunks"],
                    "char_start":    c["char_start"],
                    "char_end":      c["char_end"],
                }
                for c in batch
            ],
        )
        total += len(batch)

    return total


def query_vector_store(query_text: str, n_results: int = 5) -> list[dict]:
    """Semantic search — returns the n_results most relevant chunks.

    Embeds the query with the same model used at index time, then queries
    ChromaDB's cosine-distance index.

    Parameters
    ----------
    query_text : str
        Natural-language question or keyword phrase.
    n_results  : int
        Maximum chunks to return (clamped to collection size, default 5).

    Returns
    -------
    list[dict]  Ordered by relevance (lowest distance first). Each dict:
        text          — chunk text
        filename      — source filename  (e.g. "home_loan.pdf")
        relative_path — path relative to knowledge/
        doc_type      — "pdf" | "docx" | "txt" | "md"
        chunk_index   — 0-based chunk position within the source document
        distance      — cosine distance  (0 = identical, 2 = opposite)
    """
    model      = _get_model()
    client     = _get_client()
    collection = _get_collection(client)

    count = collection.count()
    if count == 0:
        return []

    query_embedding = model.encode([query_text], show_progress_bar=False).tolist()

    results = collection.query(
        query_embeddings = query_embedding,
        n_results        = min(n_results, count),
        include          = ["documents", "metadatas", "distances"],
    )

    return [
        {
            "text":          doc,
            "filename":      meta["filename"],
            "relative_path": meta["relative_path"],
            "doc_type":      meta["doc_type"],
            "chunk_index":   int(meta["chunk_index"]),
            "distance":      round(dist, 4),
        }
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )
    ]


def vector_store_count() -> int:
    """Return the number of chunks currently stored in the collection."""
    return _get_collection().count()


def delete_document_chunks(relative_path: str) -> int:
    """Remove all ChromaDB entries that belong to a single document.

    Finds chunks by the ``relative_path`` metadata field (stored at upsert
    time), then deletes them by their explicit IDs so the operation is safe
    even if the where-delete path has version-specific behaviour.

    Parameters
    ----------
    relative_path : str
        Path relative to knowledge/ as stored in ChromaDB metadata,
        e.g. ``"homeloan\\\\home_loan.pdf"`` (OS-native separators).

    Returns
    -------
    int   Number of chunks actually deleted.
    """
    client     = _get_client()
    collection = _get_collection(client)

    results = collection.get(where={"relative_path": relative_path})
    ids = results.get("ids", [])
    if ids:
        collection.delete(ids=ids)
    return len(ids)


def reset_vector_store() -> None:
    """Drop and recreate the collection, erasing all stored embeddings.

    Use this when document content has changed and you need a full re-index
    rather than an incremental upsert.
    """
    client = _get_client()
    try:
        client.delete_collection(_COLLECTION_NAME)
    except Exception:
        pass
    client.create_collection(_COLLECTION_NAME)
