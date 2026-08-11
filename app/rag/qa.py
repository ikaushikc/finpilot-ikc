"""RAG question-answering pipeline.

Workflow
--------
    question
      -> query_vector_store()      semantic search in ChromaDB
      -> build_document_context()  format top-N chunks for Claude
      -> ask_finpilot()            Claude answers ONLY from retrieved context
      -> (answer, sources)

Public API
----------
    build_document_context(results)  -> str
    ask_documents(question, n)       -> tuple[str, list[dict]]
"""

from rag.vector_store import query_vector_store


_ANSWER_PROMPT = """\
You are a document assistant. Answer the user's question using ONLY the \
retrieved document chunks provided below.

Rules:
- Quote specific figures, dates, and values directly from the documents.
- If the answer spans multiple chunks, synthesize them coherently.
- If the answer is not in the retrieved documents, say exactly: \
"I couldn't find that information in your documents."
- Do not invent or infer information beyond what the documents state.\
"""


def build_document_context(results: list[dict]) -> str:
    """Format query_vector_store results into a context block for Claude.

    Parameters
    ----------
    results : list[dict]
        Output of query_vector_store(). Each dict must have at least
        ``filename`` and ``text`` keys (as returned by query_vector_store).

    Returns
    -------
    str
        Multi-section string ready to inject into a prompt, e.g.::

            Retrieved Documents

            [1] Document: home_loan.pdf

            Chunk:
            Regular Monthly Payment: $3,509.19

            ----------------

            [2] Document: home_loan.pdf
            ...
    """
    if not results:
        return "(no documents retrieved)"

    sections = ["Retrieved Documents"]
    for i, hit in enumerate(results, 1):
        sections.append(
            f"[{i}] Document: {hit['filename']}\n\n"
            f"Chunk:\n{hit['text'].strip()}"
        )

    return "\n\n----------------\n\n".join(sections)


def ask_documents(question: str, n_results: int = 5) -> tuple[str, list[dict]]:
    """Full RAG pipeline: retrieve relevant chunks then answer via Claude.

    Parameters
    ----------
    question  : str   User's natural-language question.
    n_results : int   Chunks to retrieve from ChromaDB (default 5).

    Returns
    -------
    tuple[str, list[dict]]
        answer  — Claude's response grounded in retrieved chunks only.
        sources — raw result list from query_vector_store() for citation UI.
    """
    from finance_agent import ask_finpilot  # local import avoids circular dep

    results = query_vector_store(question, n_results=n_results)

    if not results:
        return (
            "The document index is empty. "
            "Run `build_vector_store(chunk_documents(load_documents()))` first.",
            [],
        )

    context = build_document_context(results)
    answer = ask_finpilot(
        _ANSWER_PROMPT,
        f"{context}\n\nQuestion: {question}",
    )
    return answer, results
