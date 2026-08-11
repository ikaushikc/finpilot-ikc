"""🤖 AI Advisor — LangGraph multi-node financial analysis with conditional routing."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import markdown as md_lib
import streamlit as st

from finpilot_graph import stream_finpilot_graph

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="AI Advisor", page_icon="🤖", layout="wide")

st.title("🤖 AI Advisor")
st.caption(
    "Powered by **LangGraph** — the planner decides which nodes to run based on "
    "your question. Document questions run only retrieval; combined questions "
    "reason across SQLite + goals + risks + ChromaDB documents."
)

# ── Architecture diagram ───────────────────────────────────────────────────────
with st.expander("How conditional routing works", expanded=False):
    st.markdown("""
**State-driven conditional edges:**

```
                    ┌─────────────┐
                    │   planner   │  sets needs_financial_analysis
                    │             │       needs_goal_analysis
                    └──────┬──────┘       needs_risk_analysis
                           │
              ┌────────────▼─────────────┐
              │  needs_financial? ──yes──► financial_analysis │
              │              no↓         └─────────┬──────────┘
              │                                    │
              │  ┌─────────────────────────────────▼───────────────────┐
              │  │  needs_goal? ──yes──► goal_analysis │                │
              │  │           no↓        └──────┬───────┘                │
              │  │                             │                         │
              │  │  ┌──────────────────────────▼──────────────────────┐ │
              │  │  │  needs_risk? ──yes──► risk_analysis │            │ │
              │  │  │            no↓        └──────┬──────┘            │ │
              └──┴──┴───────────────────────────────▼──────────────────┘ │
                                              recommendation ◄────────────┘
```

| Question type | Nodes executed |
|---|---|
| Spending / budget / cash flow | planner → financial → risk → recommendation |
| Goals / savings / on-track | planner → financial → **goal** → risk → recommendation |
| Risk / stability | planner → financial → goal → risk → recommendation |
""")

st.divider()

# ── Input ──────────────────────────────────────────────────────────────────────
question = st.text_area(
    "Ask your financial question",
    placeholder=(
        "e.g. Where am I overspending? (spending → skips goal analysis)\n"
        "e.g. Am I on track for my Emergency Fund? (goals → full workflow)\n"
        "e.g. What is my biggest financial risk right now?"
    ),
    height=100,
    key="advisor_question",
)

_RESULT_KEYS = (
    "advisor_plan", "advisor_accounts", "advisor_financial", "advisor_goals",
    "advisor_risk", "advisor_docs", "advisor_recs", "advisor_route_flags",
)

col_btn, col_clear = st.columns([2, 1])
with col_btn:
    run_clicked = st.button(
        "🚀 Run Analysis", type="primary", disabled=not question.strip()
    )
with col_clear:
    if st.button("Clear Results"):
        for key in _RESULT_KEYS:
            st.session_state.pop(key, None)
        st.rerun()

st.divider()

# ── Node metadata ──────────────────────────────────────────────────────────────
_NODE_META = {
    "planner": {
        "label": "📋 Planner",
        "caption": "Reading question and deciding which nodes to run…",
        "state_key": "advisor_plan",
        "tab_title": "📋 Plan",
        "flag": None,                  # planner always runs
    },
    "account_lookup": {
        "label": "🏦 Account Lookup",
        "caption": "Loading account summaries from database…",
        "state_key": "advisor_accounts",
        "tab_title": "🏦 Accounts",
        "flag": "needs_account_lookup",
    },
    "financial_analysis": {
        "label": "📊 Financial Analysis",
        "caption": "Analysing transactions…",
        "state_key": "advisor_financial",
        "tab_title": "📊 Financials",
        "flag": "needs_financial_analysis",
    },
    "goal_analysis": {
        "label": "🎯 Goal Analysis",
        "caption": "Reviewing savings goals…",
        "state_key": "advisor_goals",
        "tab_title": "🎯 Goals",
        "flag": "needs_goal_analysis",
    },
    "risk_analysis": {
        "label": "⚠️ Risk Analysis",
        "caption": "Assessing Income / Spending / Goal / Cash Flow risks…",
        "state_key": "advisor_risk",
        "tab_title": "⚠️ Risks",
        "flag": "needs_risk_analysis",
    },
    "document_retrieval": {
        "label": "📄 Document Retrieval",
        "caption": "Searching mortgage, insurance, and retirement documents…",
        "state_key": "advisor_docs",
        "tab_title": "📄 Documents",
        "flag": "needs_document_retrieval",
    },
    "recommendation": {
        "label": "💡 Recommendations",
        "caption": "Synthesising findings…",
        "state_key": "advisor_recs",
        "tab_title": "💡 Recommendations",
        "flag": None,                  # recommendation always runs
    },
}

_FIELD_MAP = {
    "planner":            "plan",
    "account_lookup":     "account_summary",
    "financial_analysis": "financial_summary",
    "goal_analysis":      "goal_summary",
    "risk_analysis":      "risk_summary",
    "document_retrieval": "document_context",
    "recommendation":     "recommendations",
}

# ── Run graph (streaming) ──────────────────────────────────────────────────────
if run_clicked and question.strip():
    for key in _RESULT_KEYS:
        st.session_state.pop(key, None)

    progress_area = st.empty()
    with progress_area.container():
        st.subheader("Running analysis…")
        st.caption("Waiting for planner to determine which nodes are needed…")

    for node_name, node_output in stream_finpilot_graph(question.strip()):
        meta = _NODE_META.get(node_name)
        if meta is None:
            continue

        # Store the node's primary output field
        field = _FIELD_MAP.get(node_name)
        if field:
            st.session_state[meta["state_key"]] = node_output.get(field, "")

        # Capture routing flags emitted by the planner
        if node_name == "planner":
            route_flags = {
                k: node_output.get(k, True)
                for k in (
                    "needs_financial_analysis",
                    "needs_goal_analysis",
                    "needs_risk_analysis",
                    "needs_document_retrieval",
                    "needs_account_lookup",
                )
            }
            st.session_state["advisor_route_flags"] = route_flags

            # Update progress display once we know what will run
            skipped = [
                _NODE_META[nid]["label"]
                for nid, meta in _NODE_META.items()
                if meta["flag"] and not route_flags.get(meta["flag"], True)
            ]
            with progress_area.container():
                st.subheader("Running analysis…")
                if skipped:
                    st.info(f"Skipping: {', '.join(skipped)}")
                else:
                    st.caption("Running full workflow.")

    progress_area.empty()


# ── Helpers ────────────────────────────────────────────────────────────────────

def _render_md(text: str) -> None:
    html = md_lib.markdown(
        text, extensions=["tables", "fenced_code", "nl2br", "sane_lists"]
    )
    st.markdown(html, unsafe_allow_html=True)


def _was_skipped(node_id: str) -> bool:
    """Return True if the planner decided this node should not run."""
    meta = _NODE_META[node_id]
    flag = meta["flag"]
    if flag is None:
        return False
    route_flags = st.session_state.get("advisor_route_flags")
    if route_flags is None:
        return False
    return not route_flags.get(flag, True)


def _routing_badges() -> None:
    """Render colored Yes/No badges for the four routing flags."""
    route_flags = st.session_state.get("advisor_route_flags")
    if not route_flags:
        return

    flag_labels = {
        "needs_account_lookup":     "Account Lookup",
        "needs_financial_analysis": "Financial Analysis",
        "needs_goal_analysis":      "Goal Analysis",
        "needs_risk_analysis":      "Risk Analysis",
        "needs_document_retrieval": "Doc Retrieval",
    }
    cols = st.columns(5)
    for col, (flag, label) in zip(cols, flag_labels.items()):
        needed = route_flags.get(flag, True)
        icon  = "✅" if needed else "⏭️"
        color = "#1a3a1a" if needed else "#2a2a2a"
        text  = "Run" if needed else "Skipped"
        col.markdown(
            f"<div style='background:{color};padding:6px 12px;border-radius:6px;"
            f"text-align:center'>{icon} <b>{label}</b><br>"
            f"<span style='font-size:0.85em;color:#aaa'>{text}</span></div>",
            unsafe_allow_html=True,
        )


def _render_document_chunks(raw: str) -> None:
    """Display retrieved document chunks as bordered cards."""
    sections = [s.strip() for s in raw.split("----------------") if s.strip()]
    chunks = [s for s in sections if s.startswith("[")]

    if not chunks:
        st.text(raw)
        return

    for chunk_text in chunks:
        lines = chunk_text.split("\n")
        title = lines[0].strip()  # e.g. "[1] Document: home_loan.pdf"
        chunk_start = next(
            (i for i, l in enumerate(lines) if l.strip() == "Chunk:"), None
        )
        body = (
            "\n".join(lines[chunk_start + 1 :]).strip()
            if chunk_start is not None
            else "\n".join(lines[1:]).strip()
        )
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.text(body[:500] + ("…" if len(body) > 500 else ""))


def _split_plan_text(plan: str) -> tuple[str, str]:
    """Return (routing_block_text, scope_text) from the raw planner output."""
    routing_lines, scope_lines = [], []
    in_routing = in_scope = False

    for line in plan.splitlines():
        stripped = line.strip()
        low = stripped.lower()
        if low == "routing":
            in_routing, in_scope = True, False
            continue
        if low == "scope":
            in_routing, in_scope = False, True
            continue
        if in_routing:
            routing_lines.append(line)
        elif in_scope:
            scope_lines.append(line)
        else:
            scope_lines.append(line)  # default to scope if no section header found

    return "\n".join(routing_lines), "\n".join(scope_lines)


def _risk_level_style(level: str) -> tuple[str, str]:
    return {
        "Low":    ("🟢", "#1a3a1a"),
        "Medium": ("🟡", "#3a3010"),
        "High":   ("🔴", "#3a1010"),
    }.get(level.strip(), ("⚪", "#2a2a2a"))


def _render_risk_cards(raw: str) -> None:
    sections: dict[str, dict[str, str]] = {}
    current = None
    for line in raw.splitlines():
        if line.startswith("## "):
            current = line[3:].strip()
            sections[current] = {}
        elif current and ": " in line:
            key, _, val = line.partition(": ")
            sections[current][key.strip()] = val.strip()

    expected = ["Income Risk", "Spending Risk", "Goal Risk", "Cash Flow Risk"]
    if not sections or not any(k in sections for k in expected):
        _render_md(raw)
        return

    row1, row2 = st.columns(2), st.columns(2)
    grid = [row1[0], row1[1], row2[0], row2[1]]
    for col, risk_name in zip(grid, expected):
        data    = sections.get(risk_name, {})
        level   = data.get("Level", "Unknown")
        finding = data.get("Finding", "—")
        driver  = data.get("Driver", "—")
        icon, bg = _risk_level_style(level)
        with col:
            with st.container(border=True):
                st.markdown(
                    f"<div style='background:{bg};padding:4px 10px;"
                    f"border-radius:6px;margin-bottom:8px'>"
                    f"<b>{risk_name}</b>&nbsp;&nbsp;{icon} <b>{level}</b></div>",
                    unsafe_allow_html=True,
                )
                st.markdown(f"**Finding:** {finding}")
                st.markdown(f"**Driver:** {driver}")


# ── Display results ────────────────────────────────────────────────────────────
has_results = "advisor_plan" in st.session_state

if has_results:
    q = st.session_state.get("advisor_question", question).strip()
    if q:
        st.markdown(f"> **Your question:** {q}")

    # Routing decision summary
    st.markdown("**Routing decision**")
    _routing_badges()
    st.divider()

    tabs = st.tabs([meta["tab_title"] for meta in _NODE_META.values()])

    for tab, (node_id, meta) in zip(tabs, _NODE_META.items()):
        with tab:
            if _was_skipped(node_id):
                st.markdown(
                    "<div style='background:#2a2a2a;padding:12px 16px;"
                    "border-radius:8px;color:#888'>"
                    "⏭️ <b>Skipped</b> — the planner determined this analysis "
                    "was not needed for your question.</div>",
                    unsafe_allow_html=True,
                )
                continue

            content = st.session_state.get(meta["state_key"])
            if not content:
                st.info("No output yet — run the analysis first.")
                continue

            if node_id == "planner":
                _, scope = _split_plan_text(content)
                if scope.strip():
                    st.markdown("**Analysis scope**")
                    _render_md(scope)
                else:
                    _render_md(content)

            elif node_id == "risk_analysis":
                _render_risk_cards(content)
                with st.expander("Raw risk output"):
                    st.text(content)

            elif node_id == "document_retrieval":
                st.caption("Top 5 chunks retrieved from ChromaDB (no Claude — raw document text).")
                _render_document_chunks(content)

            else:
                _render_md(content)

    # ── Node execution trace ───────────────────────────────────────────────────
    with st.expander("Node execution trace", expanded=False):
        node_order = list(_NODE_META.keys())
        for i, node_id in enumerate(node_order, start=1):
            meta = _NODE_META[node_id]
            if _was_skipped(node_id):
                icon, status = "⏭️", "skipped"
            elif meta["state_key"] in st.session_state:
                icon, status = "✅", "completed"
            else:
                icon, status = "⏳", "pending"
            st.markdown(
                f"{icon} **Step {i}: {meta['label']}** — {status}"
                f"<span style='color:#666'> ({meta['caption']})</span>",
                unsafe_allow_html=True,
            )
            if i < len(node_order):
                st.markdown("&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;↓")
