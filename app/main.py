"""FinPilotAI — Bank Transaction Analyzer (Streamlit app)."""
from datetime import datetime
from pathlib import Path
import pandas as pd
import markdown as md_lib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import streamlit as st

from database import (
    backfill_checking,
    create_account_summaries_table,
    create_processed_statements_table,
    delete_processed_statement,
    get_processed_statements,
    get_transactions_df,
    migrate_add_account_columns,
)
from import_service import auto_import_new_pdfs, import_pdf_if_new, scan_for_new_pdfs, DATA_DIR
from finance_agent import ask_finpilot
from context_builder import build_financial_context
from review_generator import generate_financial_review
from health_score import calculate_health_score
from action_plan import generate_action_plan
from rag import ask_documents, vector_store_count

DATA_DIR = Path(__file__).parent.parent / "data"
DATA_DIR.mkdir(exist_ok=True)   # ensure exists on a fresh clone


def _render_md(text: str) -> None:
    """Render markdown via the Python markdown library to avoid Streamlit's LaTeX
    processing, which misinterprets $ amounts as LaTeX math delimiters."""
    html = md_lib.markdown(
        text,
        extensions=["tables", "fenced_code", "nl2br", "sane_lists"],
    )
    st.markdown(html, unsafe_allow_html=True)

# ── page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FinPilotAI",
    page_icon="💰",
    layout="wide",
)

st.title("💰 FinPilotAI — Bank Transaction Analyzer")
st.caption(f"Reading PDFs from `{DATA_DIR}`")

# ── Run migrations and define cached loader before any UI that calls it ────────
create_processed_statements_table()
migrate_add_account_columns()
backfill_checking()
create_account_summaries_table()


@st.cache_data(show_spinner="Loading transactions from database…")
def get_data():
    return get_transactions_df()

with st.expander("📂 Data Management", expanded=False):

    upload_col, scan_col = st.columns(2)

    # ── Upload PDF ─────────────────────────────────────────────────────────────
    with upload_col:
        st.markdown("**Upload a bank statement**")
        uploaded = st.file_uploader(
            "Choose a Chase PDF statement",
            type="pdf",
            label_visibility="collapsed",
        )
        if uploaded is not None:
            dest = DATA_DIR / uploaded.name
            if dest.exists():
                st.warning(f"`{uploaded.name}` already exists in the data folder.")
            else:
                dest.write_bytes(uploaded.read())
                st.success(f"Saved `{uploaded.name}` to data folder.")

            if st.button("Import uploaded file", key="btn_import_upload"):
                result = import_pdf_if_new(dest)
                _conf_icon = {"high": "✅", "medium": "⚠️", "low": "❓"}.get(
                    result.get("confidence", ""), "❓"
                )
                if result["status"] == "success":
                    st.success(
                        f"{_conf_icon} **{result['account_name']}** "
                        f"(`{result['account_type']}`) — "
                        f"imported **{result['transaction_count']}** transactions "
                        f"({result['inserted']} new, {result['skipped']} skipped)."
                    )
                    get_data.clear()
                    st.rerun()
                elif result["status"] == "skipped":
                    st.info(
                        f"{_conf_icon} **{result['account_name']}** detected as "
                        f"`{result['account_type']}` — transaction parsing skipped. "
                        "Account summary saved."
                    )
                elif result["status"] == "duplicate":
                    st.info("This file was already imported — no new transactions added.")
                else:
                    st.error(f"Import failed: {result.get('error', 'unknown error')}")

    # ── Scan for new PDFs ──────────────────────────────────────────────────────
    with scan_col:
        st.markdown("**Scan data folder for new statements**")
        new_pdfs = scan_for_new_pdfs()
        pending_count = len(new_pdfs)

        if pending_count == 0:
            st.info("All PDFs in the data folder have already been imported.")
        else:
            st.markdown(
                f"Found **{pending_count}** unprocessed "
                f"PDF{'s' if pending_count > 1 else ''}."
            )

        if st.button(
            f"🔄 Scan & Import ({pending_count} pending)",
            key="btn_scan",
            disabled=pending_count == 0,
        ):
            with st.spinner("Importing new statements…"):
                results = auto_import_new_pdfs()

            imported = [r for r in results if r["status"] == "success"]
            skipped  = [r for r in results if r["status"] == "skipped"]
            failed   = [r for r in results if r["status"] == "failed"]

            if imported:
                total_txns = sum(r["transaction_count"] for r in imported)
                st.success(
                    f"Imported **{len(imported)}** file(s) — "
                    f"**{total_txns}** total transactions."
                )
                for r in imported:
                    _icon = {"high": "✅", "medium": "⚠️"}.get(r.get("confidence", ""), "❓")
                    st.caption(
                        f"{_icon} `{r['filename']}` → **{r['account_name']}** "
                        f"({r['transaction_count']} txns)"
                    )
            for r in skipped:
                st.info(
                    f"⏭️ `{r['filename']}` → **{r['account_name']}** "
                    "(`investment`) — skipped, summary saved."
                )
            if failed:
                for r in failed:
                    st.error(f"`{r['filename']}` failed: {r.get('error', '?')}")
            if not results:
                st.info("Nothing to import.")

            if imported:
                get_data.clear()
                st.rerun()

    st.divider()

    # ── Data Pipeline Status ───────────────────────────────────────────────────
    st.markdown("**Data Pipeline Status**")
    history_df = get_processed_statements()

    all_pdfs   = list(DATA_DIR.glob("*.pdf"))
    total_pdfs = len(all_pdfs)
    processed  = len(history_df[history_df["status"] == "success"]) if not history_df.empty else 0
    failed_ct  = len(history_df[history_df["status"] == "failed"])  if not history_df.empty else 0
    pending_display = max(0, total_pdfs - processed)

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("PDFs in data folder",  total_pdfs)
    p2.metric("Successfully imported", processed)
    p3.metric("Pending / untracked",   pending_display)
    p4.metric("Failed",                failed_ct)

    # ── Import History ─────────────────────────────────────────────────────────
    st.markdown("**Import History**")
    if history_df.empty:
        st.info("No imports recorded yet.")
    else:
        display_history = history_df.copy()
        display_history["status"] = display_history["status"].map({
            "success":   "✅ Success",
            "failed":    "❌ Failed",
            "duplicate": "⏭️ Duplicate",
        }).fillna(display_history["status"])
        display_history["file_hash"] = display_history["file_hash"].str[:12] + "…"
        display_history.columns = [
            "ID", "Filename", "Hash (preview)", "Transactions", "Imported At", "Status"
        ]
        display_history = display_history.reset_index(drop=True)
        display_history.index += 1
        st.dataframe(display_history, use_container_width=True)

    # ── Reset for re-import ────────────────────────────────────────────────────
    if not history_df.empty:
        with st.expander("🔁 Reset a statement for re-import", expanded=False):
            st.caption(
                "Use this to re-import a file that was detected incorrectly "
                "(e.g. wrong account type). Resets the import record so Scan & Import "
                "picks it up again. Existing transactions are kept — duplicates are "
                "silently skipped, only new/corrected data is added."
            )
            reset_options = {
                row["filename"]: row["file_hash"]
                for _, row in history_df.iterrows()
            }
            selected_file = st.selectbox(
                "Select statement to reset",
                options=list(reset_options.keys()),
                key="reset_select",
            )
            if st.button("🔁 Reset selected statement", key="btn_reset"):
                delete_processed_statement(reset_options[selected_file])
                st.success(
                    f"`{selected_file}` reset — it will be re-imported on the next "
                    "Scan & Import."
                )
                st.rerun()

st.divider()

# ── load data ──────────────────────────────────────────────────────────────────
df_all = get_data()

if df_all.empty:
    st.error("No transactions found. Make sure PDF files are in the `data/` folder.")
    st.stop()

# ── sidebar filters ────────────────────────────────────────────────────────────
st.sidebar.header("Filters")

months = sorted(df_all["date"].dt.to_period("M").unique())
month_labels = [str(m) for m in months]
selected_months = st.sidebar.multiselect(
    "Statement months", options=month_labels, default=month_labels
)

categories = sorted(df_all["category"].unique())
selected_cats = st.sidebar.multiselect(
    "Categories", options=categories, default=categories
)

# Allow toggling income/transfers
hide_income = st.sidebar.checkbox("Hide income & transfers", value=True)

# ── filter ─────────────────────────────────────────────────────────────────────
df = df_all.copy()

if selected_months:
    df = df[df["date"].dt.to_period("M").astype(str).isin(selected_months)]

if selected_cats:
    df = df[df["category"].isin(selected_cats)]

if hide_income:
    df = df[~df["category"].isin(["Income / Deposit", "Transfer", "Credit Card Pay"])]

# Expenses are negative amounts; make them positive for display
df_exp = df[df["amount"] < 0].copy()
df_exp["expense"] = df_exp["amount"].abs()

# ── KPI row ────────────────────────────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)

total_spend = df_exp["expense"].sum()
txn_count = len(df_exp)
avg_txn = df_exp["expense"].mean() if txn_count else 0
top_cat = df_exp.groupby("category")["expense"].sum().idxmax() if txn_count else "—"

col1.metric("Total Spending", f"${total_spend:,.2f}")
col2.metric("Transactions", txn_count)
col3.metric("Avg Transaction", f"${avg_txn:,.2f}")
col4.metric("Top Category", top_cat)

st.divider()

# ── Financial Health Score ─────────────────────────────────────────────────────
health = calculate_health_score(df_all)
total_score = health["total"]
grade = health["grade"]

if total_score >= 85:
    grade_icon = "🟢"
elif total_score >= 70:
    grade_icon = "🟡"
else:
    grade_icon = "🔴"

st.subheader("Financial Health Score")
left_score, right_score = st.columns([1, 2])

with left_score:
    st.metric(f"{grade_icon}  {grade}", f"{total_score} / 100")
    st.progress(total_score / 100)

with right_score:
    for comp in health["components"]:
        pct = comp["score"] / comp["max"]
        icon = "✅" if pct >= 0.80 else ("⚠️" if pct >= 0.64 else "🔴")
        name_col, score_col, bar_col = st.columns([3, 1, 4])
        with name_col:
            st.write(f"{icon} **{comp['name']}**")
        with score_col:
            st.write(f"{comp['score']}/{comp['max']}")
        with bar_col:
            st.progress(pct)
        st.caption(f"  {comp['detail']}")

st.divider()

# ── charts ─────────────────────────────────────────────────────────────────────
left, right = st.columns(2)

# Spending by category — horizontal bar
with left:
    st.subheader("Spending by Category")
    cat_totals = (
        df_exp.groupby("category")["expense"]
        .sum()
        .sort_values(ascending=True)
    )
    fig, ax = plt.subplots(figsize=(6, max(3, len(cat_totals) * 0.5)))
    colors = plt.cm.tab20.colors
    bars = ax.barh(cat_totals.index, cat_totals.values,
                   color=colors[:len(cat_totals)])
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.set_xlabel("Total ($)")
    ax.set_title("Spending by Category")
    for bar, val in zip(bars, cat_totals.values):
        ax.text(val + total_spend * 0.005, bar.get_y() + bar.get_height() / 2,
                f"${val:,.0f}", va="center", fontsize=8)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# Monthly trend
with right:
    st.subheader("Monthly Spending Trend")
    monthly = (
        df_exp.assign(month=df_exp["date"].dt.to_period("M").astype(str))
        .groupby("month")["expense"]
        .sum()
        .sort_index()
    )
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    ax2.bar(range(len(monthly)), monthly.values, color="#4C78A8")
    ax2.set_xticks(range(len(monthly)))
    ax2.set_xticklabels(monthly.index, rotation=30, ha="right", fontsize=8)
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax2.set_ylabel("Total Spending ($)")
    ax2.set_title("Monthly Spending")
    for i, val in enumerate(monthly.values):
        ax2.text(i, val + monthly.values.max() * 0.01, f"${val:,.0f}",
                 ha="center", fontsize=7)
    fig2.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

st.divider()

# ── top 10 expenses ────────────────────────────────────────────────────────────
st.subheader("Top 10 Expenses")
top10 = (
    df_exp.nlargest(10, "expense")[["date", "description", "category", "expense", "source_file"]]
    .rename(columns={"expense": "amount ($)", "source_file": "statement"})
    .assign(date=lambda d: d["date"].dt.strftime("%Y-%m-%d"),
            **{"amount ($)": lambda d: d["amount ($)"].map("${:,.2f}".format)})
    .reset_index(drop=True)
)
top10.index += 1
st.dataframe(top10, use_container_width=True)

st.divider()

# ── summary statistics ─────────────────────────────────────────────────────────
st.subheader("Summary Statistics")

stat_col1, stat_col2 = st.columns(2)

with stat_col1:
    st.markdown("**By Category**")
    cat_stats = (
        df_exp.groupby("category")["expense"]
        .agg(["sum", "mean", "count", "max"])
        .rename(columns={"sum": "Total ($)", "mean": "Avg ($)", "count": "# Txns", "max": "Largest ($)"})
        .sort_values("Total ($)", ascending=False)
    )
    for col in ["Total ($)", "Avg ($)", "Largest ($)"]:
        cat_stats[col] = cat_stats[col].map("${:,.2f}".format)
    st.dataframe(cat_stats, use_container_width=True)

with stat_col2:
    st.markdown("**By Month**")
    month_stats = (
        df_exp.assign(month=df_exp["date"].dt.to_period("M").astype(str))
        .groupby("month")["expense"]
        .agg(["sum", "mean", "count", "max"])
        .rename(columns={"sum": "Total ($)", "mean": "Avg ($)", "count": "# Txns", "max": "Largest ($)"})
        .sort_index()
    )
    for col in ["Total ($)", "Avg ($)", "Largest ($)"]:
        month_stats[col] = month_stats[col].map("${:,.2f}".format)
    st.dataframe(month_stats, use_container_width=True)

st.divider()

# ── raw transaction table ──────────────────────────────────────────────────────
with st.expander("All Transactions (filtered)"):
    display_df = df_exp[["date", "description", "category", "expense", "source_file"]].copy()
    display_df["date"] = display_df["date"].dt.strftime("%Y-%m-%d")
    display_df["expense"] = display_df["expense"].map("${:,.2f}".format)
    display_df = display_df.rename(columns={"expense": "amount ($)", "source_file": "statement"})
    display_df = display_df.reset_index(drop=True)
    display_df.index += 1
    st.dataframe(display_df, use_container_width=True)

st.divider()

# ── Financial Review ───────────────────────────────────────────────────────────
st.subheader("Financial Review")

if st.button("📋 Generate Financial Review", type="secondary"):
    with st.spinner("Generating your financial review…"):
        review_df = get_transactions_df()
        review, saved_path = generate_financial_review(review_df)
    st.session_state["current_review"] = review
    st.session_state["current_review_label"] = saved_path.name
    st.caption(f"Saved to: `{saved_path}`")

if "current_review" in st.session_state:
    _render_md(st.session_state["current_review"])

# ── Past Reviews ───────────────────────────────────────────────────────────────
REPORTS_DIR = Path(__file__).parent.parent / "reports"
REPORTS_DIR.mkdir(exist_ok=True)   # ensure exists on a fresh clone
past_reports = sorted(REPORTS_DIR.glob("financial_review_*.md"), reverse=True)

if past_reports:
    st.markdown("**Past Reviews**")
    for report_path in past_reports:
        # financial_review_2026_08_10.md  →  2026 Aug 10
        parts = report_path.stem.replace("financial_review_", "").split("_")
        try:
            label = datetime.strptime("_".join(parts), "%Y_%m_%d").strftime("%B %d, %Y")
        except ValueError:
            label = report_path.stem
        if st.button(f"📄 {label}", key=f"past_{report_path.name}"):
            st.session_state["current_review"] = report_path.read_text(encoding="utf-8")
            st.session_state["current_review_label"] = label
            st.rerun()

st.divider()

# ── 30-Day Action Plan ────────────────────────────────────────────────────────
st.subheader("Next 30 Day Action Plan")

if st.button("🎯 Generate Action Plan", type="secondary"):
    with st.spinner("Building your action plan…"):
        plan_df = get_transactions_df()
        plan_text = generate_action_plan(plan_df)
    st.session_state["action_plan"] = plan_text

if "action_plan" in st.session_state:
    raw = st.session_state["action_plan"]
    for block in raw.strip().split("\n\n"):
        lines = {
            k.strip(): v.strip()
            for line in block.splitlines()
            if ": " in line
            for k, v in [line.split(": ", 1)]
        }
        if not lines:
            continue
        priority = lines.get("Priority", "")
        color = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}.get(priority, "⚪")
        with st.container(border=True):
            st.markdown(f"**{color} Priority: {priority}**")
            st.markdown(f"**Action:** {lines.get('Action', '')}")
            st.markdown(f"**Why:** {lines.get('Why', '')}")
            st.markdown(f"**Expected Benefit:** {lines.get('Expected Benefit', '')}")

st.divider()

# ── Ask My Documents (RAG) ────────────────────────────────────────────────────
st.subheader("📚 Ask My Documents")

try:
    _vs_count = vector_store_count()
except Exception:
    _vs_count = 0

if _vs_count == 0:
    st.warning(
        "Document index is empty. "
        "Build it once by running `build_vector_store(chunk_documents(load_documents()))` "
        "from a Python shell or the RAG notebook."
    )
else:
    st.caption(f"{_vs_count} chunks indexed from `knowledge/` documents.")

doc_question = st.text_input(
    "Ask about your mortgage, insurance, or retirement documents",
    placeholder="e.g. What is my monthly mortgage payment?",
    key="doc_question",
)

if st.button("🔍 Search Documents", type="primary", key="btn_doc_search"):
    if not doc_question.strip():
        st.warning("Enter a question first.")
    elif _vs_count == 0:
        st.error("Build the document index before searching.")
    else:
        with st.spinner("Searching documents and asking Claude…"):
            _doc_answer, _doc_sources = ask_documents(doc_question.strip(), n_results=5)
        st.session_state["doc_answer"]  = _doc_answer
        st.session_state["doc_sources"] = _doc_sources

if "doc_answer" in st.session_state:
    _render_md(st.session_state["doc_answer"])

    _sources = st.session_state.get("doc_sources", [])
    if _sources:
        with st.expander(f"View {len(_sources)} source chunks", expanded=False):
            for _i, _hit in enumerate(_sources, 1):
                st.markdown(
                    f"**[{_i}]** `{_hit['filename']}` "
                    f"— chunk {_hit['chunk_index']} "
                    f"— relevance distance: `{_hit['distance']}`"
                )
                st.text(_hit["text"][:500])
                if _i < len(_sources):
                    st.divider()

st.divider()

# ── FinPilot AI Assistant ──────────────────────────────────────────────────────
st.subheader("Ask FinPilot")

question = st.text_input(
    "What financial insights would you like?",
    placeholder="e.g. Where am I overspending? How can I reduce my monthly expenses?",
)

if st.button("Analyze", type="primary") and question:
    with st.spinner("FinPilot is thinking…"):
        df = get_transactions_df()
        context = build_financial_context(df)
        answer = ask_finpilot(question, context)
    _render_md(answer)
