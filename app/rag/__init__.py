"""FinPilotAI — RAG (Retrieval-Augmented Generation) package.

Pipeline
--------
    docs   = load_documents()             # load all files from knowledge/
    chunks = chunk_documents(docs)        # 1000-char / 200-overlap chunks
    n      = build_vector_store(chunks)   # embed + persist to vector_db/

    answer, sources = ask_documents("What is my mortgage payment?")
"""
from rag.chunker import ChunkRecord, chunk_documents
from rag.knowledge_service import (
    CATEGORY_DIRS,
    ValidationError,
    delete_document,
    ingest_document,
    reindex_all,
)
from rag.loader import KNOWLEDGE_DIR, DocumentRecord, load_documents, load_single_file
from rag.qa import ask_documents, build_document_context
from rag.vector_store import (
    VECTOR_DB_DIR,
    build_vector_store,
    delete_document_chunks,
    query_vector_store,
    reset_vector_store,
    vector_store_count,
)

__all__ = [
    # loader
    "load_documents",
    "load_single_file",
    "DocumentRecord",
    "KNOWLEDGE_DIR",
    # knowledge service
    "ingest_document",
    "delete_document",
    "reindex_all",
    "ValidationError",
    "CATEGORY_DIRS",
    # chunker
    "chunk_documents",
    "ChunkRecord",
    # vector store
    "build_vector_store",
    "delete_document_chunks",
    "query_vector_store",
    "vector_store_count",
    "reset_vector_store",
    "VECTOR_DB_DIR",
    # QA
    "ask_documents",
    "build_document_context",
]
