"""📚 Knowledge Base — upload, index, and manage knowledge documents."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import streamlit as st

from database import create_knowledge_documents_table, get_knowledge_documents
from rag import KNOWLEDGE_DIR
from rag.knowledge_service import (
    CATEGORY_DIRS,
    ValidationError,
    delete_document,
    ingest_document,
    reindex_all,
)
from rag.vector_store import vector_store_count

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Knowledge Base", page_icon="📚", layout="wide")

st.title("📚 Knowledge Base")
st.caption(
    "Upload PDF, DOCX, TXT, or MD documents into each category. "
    "FinPilot extracts, chunks, and embeds them for AI-powered Q&A."
)

create_knowledge_documents_table()

# ── Global status bar ─────────────────────────────────────────────────────────
try:
    _vs_count = vector_store_count()
except Exception:
    _vs_count = 0

_all_docs = get_knowledge_documents()
_indexed_count   = len(_all_docs[_all_docs["status"] == "Indexed"])   if not _all_docs.empty else 0
_failed_count    = len(_all_docs[_all_docs["status"] == "Failed"])    if not _all_docs.empty else 0
_duplicate_count = len(_all_docs[_all_docs["status"] == "Duplicate"]) if not _all_docs.empty else 0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Chunks in vector store", _vs_count)
c2.metric("Documents indexed",      _indexed_count)
c3.metric("Failed",                 _failed_count)
c4.metric("Duplicates skipped",     _duplicate_count)

st.divider()

# ── Shared helpers ─────────────────────────────────────────────────────────────

_STATUS_ICONS = {
    "Indexed":   "✅ Indexed",
    "Failed":    "❌ Failed",
    "Duplicate": "⏭️ Duplicate",
    "Pending":   "⏳ Pending",
}


def _render_doc_table(subset: pd.DataFrame) -> None:
    """Render a compact document status table."""
    if subset.empty:
        st.info("No documents in this category yet. Upload one above.")
        return

    display = subset.copy()
    display["Status"]     = display["status"].map(_STATUS_ICONS).fillna(display["status"])
    display["File Type"]  = display["filename"].apply(
        lambda f: Path(f).suffix.upper().lstrip(".")
    )
    display["indexed_at"] = pd.to_datetime(
        display["indexed_at"], errors="coerce"
    ).dt.strftime("%Y-%m-%d %H:%M").fillna("—")
    display["chunk_count"] = display["chunk_count"].where(
        display["status"] == "Indexed", other="—"
    )

    has_errors = (display["status"] == "Failed").any()
    cols   = ["filename", "File Type", "Status", "chunk_count", "indexed_at"]
    rename = {
        "filename":    "Document",
        "chunk_count": "Chunks",
        "indexed_at":  "Indexed At",
    }
    if has_errors:
        cols.append("error_message")
        rename["error_message"] = "Error"

    st.dataframe(
        display[cols].rename(columns=rename).reset_index(drop=True),
        use_container_width=True,
    )

    # Per-document detail cards for failures
    failed_rows = subset[subset["status"] == "Failed"]
    if not failed_rows.empty:
        with st.expander(f"❌ {len(failed_rows)} failed document(s) — click for details"):
            for _, row in failed_rows.iterrows():
                with st.container(border=True):
                    st.markdown(
                        f"**{row['filename']}** — "
                        f"`{Path(row['filename']).suffix.upper().lstrip('.')}`"
                    )
                    st.error(row.get("error_message") or "Unknown error")


def _render_delete_section(category: str, cat_docs: pd.DataFrame) -> None:
    """Selectbox + delete button for one category tab."""
    if cat_docs.empty:
        return

    with st.expander("🗑️ Delete a Document", expanded=False):
        st.caption(
            "Removes the file from disk, all vector chunks from ChromaDB, "
            "and the database record. This cannot be undone."
        )

        def _row_label(r) -> str:
            chunks = f"{int(r['chunk_count'])} chunks" if r["status"] == "Indexed" else r["status"]
            return f"{r['filename']}  ·  {chunks}"

        labels     = cat_docs.apply(_row_label, axis=1).tolist()
        sel_idx    = st.selectbox(
            "Select document",
            range(len(labels)),
            format_func=lambda i: labels[i],
            key=f"del_sel_{category}",
        )
        selected   = cat_docs.iloc[sel_idx]

        col_btn, col_info = st.columns([1, 3])
        with col_btn:
            delete_clicked = st.button(
                "🗑️ Delete", type="secondary", key=f"del_btn_{category}"
            )
        with col_info:
            chunks_note = (
                f"{int(selected['chunk_count'])} vector chunks"
                if selected["status"] == "Indexed"
                else "no vector chunks (document was not successfully indexed)"
            )
            st.warning(
                f"**{selected['filename']}** — will permanently delete the file, "
                f"{chunks_note}, and the database record."
            )

        if delete_clicked:
            with st.spinner(f"Deleting {selected['filename']}…"):
                try:
                    result = delete_document(
                        filename=selected["filename"],
                        file_hash=selected["file_hash"],
                        document_type=selected["document_type"],
                    )
                    st.success(
                        f"Deleted **{selected['filename']}** — "
                        f"{result['deleted_chunks']} chunks removed from vector store."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Delete failed: {exc}")


def _chunk_summary(subset: pd.DataFrame) -> None:
    """Show a brief chunking summary bar for a category."""
    if subset.empty:
        return
    indexed = subset[subset["status"] == "Indexed"]
    total_chunks = int(indexed["chunk_count"].sum()) if not indexed.empty else 0
    doc_count    = len(indexed)
    avg_chunks   = round(total_chunks / doc_count, 1) if doc_count else 0

    s1, s2, s3 = st.columns(3)
    s1.metric("Documents indexed", doc_count)
    s2.metric("Total chunks",      total_chunks)
    s3.metric("Avg chunks / doc",  avg_chunks)


def _render_upload_section(category: str, dest_dir: Path) -> None:
    """Upload widget + index button for one category."""
    col_left, col_right = st.columns([3, 1])

    with col_left:
        uploaded = st.file_uploader(
            "Choose a file",
            type=["pdf", "docx", "txt", "md"],
            help="PDF, DOCX, TXT, or MD — maximum 50 MB.",
            key=f"uploader_{category}",
        )

    with col_right:
        folder_name = dest_dir.name
        st.caption(f"Destination folder")
        st.code(f"knowledge/{folder_name}/", language=None)
        file_count = sum(1 for f in dest_dir.rglob("*") if f.is_file()) if dest_dir.exists() else 0
        st.metric("Files on disk", file_count)

    if uploaded is not None:
        file_bytes = uploaded.read()
        size_kb    = len(file_bytes) / 1024
        st.caption(
            f"**{uploaded.name}** — {size_kb:,.1f} KB — "
            f"`{Path(uploaded.name).suffix.upper().lstrip('.')}`"
        )

        if st.button("📥 Index Document", type="primary", key=f"btn_index_{category}"):
            with st.spinner(f"Indexing {uploaded.name}…"):
                result = ingest_document(uploaded.name, file_bytes, document_type=category)

            if result["status"] == "Indexed":
                st.success(
                    f"Indexed **{uploaded.name}** — "
                    f"**{result['chunk_count']}** chunks stored in vector database."
                )
                st.rerun()
            elif result["status"] == "Duplicate":
                st.info(
                    f"**{uploaded.name}** is already in the knowledge base. "
                    "No new chunks were added."
                )
            else:
                st.error(f"Failed to index **{uploaded.name}**:\n\n{result['error']}")


def _category_tab(category: str, emoji: str, label: str) -> None:
    """Full content for a single category tab."""
    dest_dir = CATEGORY_DIRS[category]

    st.subheader(f"{emoji} {label} Documents")

    # Upload section
    _render_upload_section(category, dest_dir)

    st.divider()

    # Refresh after potential upload
    docs_df = get_knowledge_documents()
    cat_docs = (
        docs_df[docs_df["document_type"] == category].reset_index(drop=True)
        if not docs_df.empty else pd.DataFrame()
    )

    # Chunking summary
    _chunk_summary(cat_docs)

    st.markdown("**Document Status**")
    _render_doc_table(cat_docs)

    _render_delete_section(category, cat_docs)


# ── Tabs ───────────────────────────────────────────────────────────────────────

tab_mortgage, tab_insurance, tab_retirement, tab_dashboard = st.tabs([
    "🏠 Mortgage",
    "🛡️ Insurance",
    "🏦 Retirement",
    "📊 All Documents",
])

with tab_mortgage:
    _category_tab("mortgage", "🏠", "Mortgage")

with tab_insurance:
    _category_tab("insurance", "🛡️", "Insurance")

with tab_retirement:
    _category_tab("retirement", "🏦", "Retirement")

# ── Dashboard tab ──────────────────────────────────────────────────────────────

with tab_dashboard:
    st.subheader("All Documents")

    docs_df = get_knowledge_documents()

    if docs_df.empty:
        st.info(
            "No documents tracked yet. "
            "Upload a file in one of the category tabs, "
            "or click **Reindex** below to scan the `knowledge/` folder."
        )
    else:
        display = docs_df.copy()
        display["Status"]     = display["status"].map(_STATUS_ICONS).fillna(display["status"])
        display["File Type"]  = display["filename"].apply(
            lambda f: Path(f).suffix.upper().lstrip(".")
        )
        display["indexed_at"] = pd.to_datetime(
            display["indexed_at"], errors="coerce"
        ).dt.strftime("%Y-%m-%d %H:%M").fillna("—")
        display["chunk_count"] = display["chunk_count"].where(
            display["status"] == "Indexed", other="—"
        )

        _cat_label = {
            "mortgage":   "🏠 Mortgage",
            "insurance":  "🛡️ Insurance",
            "retirement": "🏦 Retirement",
            "other":      "📁 Other",
        }
        display["Category"] = display["document_type"].map(_cat_label).fillna(display["document_type"])

        has_errors = (display["status"] == "Failed").any()
        cols   = ["Category", "filename", "File Type", "Status", "chunk_count", "indexed_at"]
        rename = {
            "filename":    "Document",
            "chunk_count": "Chunks",
            "indexed_at":  "Indexed At",
        }
        if has_errors:
            cols.append("error_message")
            rename["error_message"] = "Error"

        st.dataframe(
            display[cols].rename(columns=rename).reset_index(drop=True),
            use_container_width=True,
        )

        failed_rows = docs_df[docs_df["status"] == "Failed"]
        if not failed_rows.empty:
            with st.expander(f"❌ {len(failed_rows)} failed document(s)"):
                for _, row in failed_rows.iterrows():
                    with st.container(border=True):
                        st.markdown(f"**{row['filename']}** — `{row['document_type']}`")
                        st.error(row.get("error_message") or "Unknown error")

        _render_delete_section("all", docs_df)

    st.divider()

    # ── Reindex ────────────────────────────────────────────────────────────────
    st.subheader("🔄 Reindex Knowledge Base")
    st.caption(
        "Clears the vector store and re-embeds every document in `knowledge/`. "
        "Discovers files in all subfolders (homeloan/, insurance/, retirement/) "
        "including files placed there manually. "
        "Q&A will be unavailable during reindex."
    )

    col_btn, col_warn = st.columns([1, 3])
    with col_btn:
        reindex_clicked = st.button("🔄 Reindex All", type="secondary", key="btn_reindex")
    with col_warn:
        st.warning(
            "This clears all existing embeddings before rebuilding. "
            "After reindex, document categories are inferred from their subfolder."
        )

    if reindex_clicked:
        with st.spinner("Reindexing all knowledge documents…"):
            results = reindex_all()

        if not results:
            st.warning("No documents found in `knowledge/` to reindex.")
        else:
            ok  = [r for r in results if r["status"] == "Indexed"]
            bad = [r for r in results if r["status"] == "Failed"]

            if ok:
                total_chunks = sum(r["chunk_count"] for r in ok)
                st.success(
                    f"Reindexed **{len(ok)}** document(s) — "
                    f"**{total_chunks}** total chunks stored."
                )
            for r in bad:
                st.error(f"`{r['filename']}` failed: {r.get('error', 'unknown error')}")

            with st.expander("Reindex details", expanded=True):
                result_df = pd.DataFrame(results)[
                    ["filename", "document_type", "status", "chunk_count"]
                ]
                result_df.columns = ["Document", "Category", "Status", "Chunks"]
                st.dataframe(result_df, use_container_width=True)

        st.rerun()
