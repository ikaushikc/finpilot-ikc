"""FinPilotAI — LangGraph multi-node agent with conditional routing.

Graph topology (conditional):

  planner ──► financial_analysis ──► goal_analysis ──► risk_analysis ──► document_retrieval ──► recommendation
          └──────────────────────► goal_analysis ┘
          └────────────────────────────────────► risk_analysis ┘
          └──────────────────────────────────────────────────► document_retrieval ┘
          └──────────────────────────────────────────────────────────────────────► recommendation

The planner sets four routing flags; only the required nodes execute.

State fields
------------
user_question              Input from the user (set before invocation).
needs_financial_analysis   Flag → financial_analysis node.
needs_goal_analysis        Flag → goal_analysis node.
needs_risk_analysis        Flag → risk_analysis node.
needs_document_retrieval   Flag → document_retrieval node.
plan                       Scope breakdown from planner_node.
financial_summary          Transaction analysis from financial_analysis_node.
goal_summary               Goal analysis from goal_analysis_node.
risk_summary               Risk ratings from risk_analysis_node.
document_context           Retrieved chunks from document_retrieval_node (no Claude).
recommendations            Final synthesis from recommendation_node.
"""
from typing import TypedDict

from langgraph.graph import END, StateGraph

from context_builder import build_financial_context
from database import get_account_summaries, get_transactions_df
from finance_agent import ask_finpilot
from goal_advisor import _build_goals_context
from goals import create_goals_table, get_goals
from rag import build_document_context, query_vector_store


# ── State schema ──────────────────────────────────────────────────────────────

class FinPilotState(TypedDict):
    user_question: str
    # Routing flags — set by planner_node, read by conditional edges
    needs_financial_analysis: bool
    needs_goal_analysis: bool
    needs_risk_analysis: bool
    needs_document_retrieval: bool
    needs_account_lookup: bool          # fast path: no transaction scan, no Claude call
    # Node outputs
    plan: str
    account_summary: str                # output of account_lookup_node
    financial_summary: str
    goal_summary: str
    risk_summary: str
    document_context: str   # raw retrieved chunks — no Claude, just ChromaDB results
    recommendations: str


# ── Prompts ───────────────────────────────────────────────────────────────────

_PLANNER_PROMPT = """\
You are FinPilot's planning agent. The user has asked a financial question.
Decide which analyses are required, then describe your analysis scope.

Output EXACTLY this structure — the ROUTING block MUST come first, verbatim:

ROUTING
needs_financial_analysis: yes|no
needs_goal_analysis: yes|no
needs_risk_analysis: yes|no
needs_document_retrieval: yes|no
needs_account_lookup: yes|no

SCOPE
- <bullet: what you will look for and why, tailored to the question>
- <bullet>
- <bullet>
(3–5 bullets total)

Routing rules:
- needs_account_lookup     = yes  ONLY when the question is asking which accounts are on file, which credit cards
                                  exist, account types, balances, credit limits, APR, due dates, or account identity.
                                  Examples: "which credit cards do I have", "what accounts are imported",
                                  "show me my credit card details", "what is my credit limit".
                                  When needs_account_lookup = yes, set needs_financial_analysis = no,
                                  needs_goal_analysis = no, needs_risk_analysis = no, needs_document_retrieval = no
                                  (unless the question also asks for spending/goals/documents).
- needs_financial_analysis = yes  when the question involves spending, income, transactions, budgets, or cash flow
- needs_goal_analysis      = yes  when the question mentions goals, savings targets, timelines, or "on track"
- needs_risk_analysis      = yes  when the question involves risk, stability, vulnerability, or "biggest problem"
- needs_document_retrieval = yes  when the question involves mortgage details, insurance policy, retirement plan
                                  documents, payment amounts, deductibles, coverage limits — i.e. information in
                                  uploaded PDF documents (NOT credit card statements or bank statements)
- Spending-only questions (no mention of goals or documents): needs_goal_analysis = no, needs_document_retrieval = no
- Goal questions: needs_financial_analysis = yes, needs_goal_analysis = yes
- Document questions (e.g. "what is my deductible?"): needs_financial_analysis = no, needs_goal_analysis = no,
                                                       needs_risk_analysis = no, needs_document_retrieval = yes
- Cross-cutting questions (e.g. "how does my mortgage affect my retirement?"): all four = yes
- When in doubt on any flag: default to yes

Do not answer the question. Only plan what to analyse.\
"""

_FINANCIAL_PROMPT = """\
You are FinPilot's financial analysis agent. Using the transaction data provided,
answer the user's question with precision.

Requirements:
- Cite specific dollar amounts and category names from the data.
- Identify the top 2-3 spending patterns most relevant to the question.
- Note any month-over-month trends that are relevant.
- Keep the response to 3-4 focused paragraphs.
- Do NOT answer questions about goals — that is handled separately."""

_GOAL_PROMPT = """\
You are FinPilot's goal analysis agent. Using the savings goals data provided,
answer the user's question as it relates to their goals.

Requirements:
- Reference specific goal names, amounts, and health statuses from the data.
- Identify which goals are on track and which are at risk given the question context.
- Note any misalignment between contribution rates and target dates.
- If the user's question is not related to goals, briefly confirm goals look healthy
  (or flag any concerns) and note they are secondary to the main question.
- Keep the response to 2-3 focused paragraphs."""

_RISK_PROMPT = """\
You are FinPilot's risk analysis agent. You have received a financial analysis
and a goal analysis. Your job is to identify and rate four specific risk types.

Output EXACTLY this structure — four sections, no extra text before or after:

## Income Risk
Level: <Low|Medium|High>
Finding: <one sentence citing a specific number that drives this rating>
Driver: <primary cause — e.g. single income source, irregular payroll, low payroll-to-expense ratio>

## Spending Risk
Level: <Low|Medium|High>
Finding: <one sentence citing the most concerning spending pattern or category amount>
Driver: <primary cause — e.g. top category exceeds X% of income, month-over-month spike>

## Goal Risk
Level: <Low|Medium|High>
Finding: <one sentence citing a specific goal name, progress %, or shortfall amount>
Driver: <primary cause — e.g. contribution rate below required, target date approaching>

## Cash Flow Risk
Level: <Low|Medium|High>
Finding: <one sentence citing average monthly balance or income-minus-expenses figure>
Driver: <primary cause — e.g. expenses exceed income in N months, thin buffer>

Rating guide:
- Low    = no immediate concern, minor monitoring needed
- Medium = actionable within 90 days to avoid a problem
- High   = needs attention now, risk of financial harm within 30 days

Be precise. Cite actual figures from the provided analyses.\
"""

_RECOMMENDATION_PROMPT = """\
You are FinPilot's recommendation agent. You have access to some or all of:
1. The user's original question (always present).
2. A financial transaction analysis (present if financial analysis was run).
3. A savings goal analysis (present if goal analysis was run).
4. A risk assessment with Low/Medium/High ratings (present if risk analysis was run).
5. Retrieved document context from mortgage, insurance, and retirement documents
   (present if document retrieval was run).

Only reference sections that are present in the context. Synthesise whatever is
available into a final, actionable response for the user.

When document context is present, cite specific figures from the documents
(payment amounts, deductibles, policy limits, contribution rates, account numbers)
to ground your recommendations in verified facts from the user's actual documents.

Format:
## Direct Answer
<Answer the user's question in 2-3 sentences, citing the most important number.>

## Key Findings
<3 bullet points — one financial, one goal-related or document-sourced, one forward-looking.>

## Recommended Next Steps
<Exactly 3 numbered actions the user can take in the next 30 days.
 Each action must reference a specific amount or category from the data.>\
"""


# ── Routing helpers ───────────────────────────────────────────────────────────

def _parse_routing_flags(text: str) -> dict:
    """Extract yes/no routing flags from the planner's output.

    needs_account_lookup defaults to False (opt-in only).
    All others default to True so parse failures run the full workflow.
    """
    flags: dict[str, bool] = {
        "needs_financial_analysis": True,
        "needs_goal_analysis":      True,
        "needs_risk_analysis":      True,
        "needs_document_retrieval": True,
        "needs_account_lookup":     False,   # opt-in; don't run by default
    }
    for line in text.splitlines():
        clean = line.strip().lower().lstrip("#*- ")
        for flag in flags:
            if clean.startswith(flag + ":"):
                value = clean.split(":", 1)[1].strip().lstrip("*_ ")
                flags[flag] = value.startswith("y") or value in ("true", "1")
                break
    return flags


def _route_after_planner(state: FinPilotState) -> str:
    if state["needs_financial_analysis"]:  return "financial_analysis"
    if state["needs_account_lookup"]:      return "account_lookup"
    if state["needs_goal_analysis"]:       return "goal_analysis"
    if state["needs_risk_analysis"]:       return "risk_analysis"
    if state["needs_document_retrieval"]:  return "document_retrieval"
    return "recommendation"


def _route_after_account_lookup(state: FinPilotState) -> str:
    if state["needs_goal_analysis"]:       return "goal_analysis"
    if state["needs_risk_analysis"]:       return "risk_analysis"
    if state["needs_document_retrieval"]:  return "document_retrieval"
    return "recommendation"


def _route_after_financial(state: FinPilotState) -> str:
    if state["needs_goal_analysis"]:       return "goal_analysis"
    if state["needs_risk_analysis"]:       return "risk_analysis"
    if state["needs_document_retrieval"]:  return "document_retrieval"
    return "recommendation"


def _route_after_goal(state: FinPilotState) -> str:
    if state["needs_risk_analysis"]:       return "risk_analysis"
    if state["needs_document_retrieval"]:  return "document_retrieval"
    return "recommendation"


def _route_after_risk(state: FinPilotState) -> str:
    if state["needs_document_retrieval"]:  return "document_retrieval"
    return "recommendation"


# ── Node functions ────────────────────────────────────────────────────────────

def planner_node(state: FinPilotState) -> dict:
    """Classify the question, set routing flags, and describe the analysis scope."""
    plan = ask_finpilot(_PLANNER_PROMPT, f'User question: "{state["user_question"]}"')
    flags = _parse_routing_flags(plan)
    return {"plan": plan, **flags}


def account_lookup_node(state: FinPilotState) -> dict:
    """Return account summaries directly from SQLite — no Claude call, no transaction scan.

    Used for pure account-identity questions: 'which credit cards do I have',
    'what accounts are imported', 'what is my credit limit', etc.
    Answers in ~50ms instead of the 10–30s full financial analysis path.
    """
    summaries = get_account_summaries()
    if summaries.empty:
        return {"account_summary": "No account summaries found. Import bank statements first."}

    lines = ["=== ACCOUNTS ON FILE ==="]
    for idx, row in summaries.iterrows():
        last4 = f" (...{row['account_last4']})" if row.get("account_last4") else ""
        lines.append(f"\n  Account {idx + 1}: {row['account_name']}{last4}  [{row['account_type']}]")
        if row.get("statement_date"):
            lines.append(f"    Statement date  : {row['statement_date']}")
        if row.get("balance") is not None:
            label = "Balance" if row["account_type"] in ("checking", "savings") else "New Balance"
            lines.append(f"    {label:<16}: ${row['balance']:>12,.2f}")
        if row.get("available_balance") is not None:
            lines.append(f"    Available       : ${row['available_balance']:>12,.2f}")
        if row.get("credit_limit") is not None:
            lines.append(f"    Credit Limit    : ${row['credit_limit']:>12,.2f}")
        if row.get("minimum_payment") is not None:
            lines.append(f"    Min Payment Due : ${row['minimum_payment']:>12,.2f}")
        if row.get("payment_due_date"):
            lines.append(f"    Payment Due Date: {row['payment_due_date']}")
        if row.get("apr") is not None:
            apr_label = "APY" if row["account_type"] == "savings" else "APR"
            lines.append(f"    {apr_label:<16}: {row['apr']:.2f}%")

    return {"account_summary": "\n".join(lines)}


def financial_analysis_node(state: FinPilotState) -> dict:
    """Load transactions from SQLite and produce a financial analysis."""
    df = get_transactions_df()
    context = build_financial_context(df)
    analysis = ask_finpilot(
        f"{_FINANCIAL_PROMPT}\n\nUser question: {state['user_question']}",
        context,
    )
    return {"financial_summary": analysis}


def goal_analysis_node(state: FinPilotState) -> dict:
    """Load goals from SQLite and produce a goal-focused analysis."""
    create_goals_table()
    goals_df = get_goals()
    context = _build_goals_context(goals_df)
    analysis = ask_finpilot(
        f"{_GOAL_PROMPT}\n\nUser question: {state['user_question']}",
        context,
    )
    return {"goal_summary": analysis}


def risk_analysis_node(state: FinPilotState) -> dict:
    """Assess Income, Spending, Goal, and Cash Flow risks from prior analyses."""
    combined_context = (
        f"=== FINANCIAL ANALYSIS ===\n{state['financial_summary']}\n\n"
        f"=== GOAL ANALYSIS ===\n{state['goal_summary']}"
    )
    risk = ask_finpilot(_RISK_PROMPT, combined_context)
    return {"risk_summary": risk}


def document_retrieval_node(state: FinPilotState) -> dict:
    """Semantic search over ChromaDB — stores retrieved chunks in state.

    No Claude call here. This node only fetches relevant document chunks
    so the recommendation_node can incorporate verified document facts.
    """
    results = query_vector_store(state["user_question"], n_results=5)
    context = build_document_context(results)
    return {"document_context": context}


def recommendation_node(state: FinPilotState) -> dict:
    """Synthesise all available analyses into final recommendations."""
    parts = []
    if state.get("account_summary"):
        parts.append(f"=== ACCOUNTS ON FILE ===\n{state['account_summary']}")
    if state.get("financial_summary"):
        parts.append(f"=== FINANCIAL ANALYSIS ===\n{state['financial_summary']}")
    if state.get("goal_summary"):
        parts.append(f"=== GOAL ANALYSIS ===\n{state['goal_summary']}")
    if state.get("risk_summary"):
        parts.append(f"=== RISK ASSESSMENT ===\n{state['risk_summary']}")
    if state.get("document_context"):
        parts.append(f"=== RETRIEVED DOCUMENTS ===\n{state['document_context']}")

    combined_context = "\n\n".join(parts) if parts else "No prior analysis available."
    synthesis = ask_finpilot(
        f"{_RECOMMENDATION_PROMPT}\n\nUser question: {state['user_question']}",
        combined_context,
    )
    return {"recommendations": synthesis}


# ── Graph factory ─────────────────────────────────────────────────────────────

def build_graph():
    """Compile and return the FinPilot LangGraph with conditional routing."""
    builder = StateGraph(FinPilotState)

    builder.add_node("planner",             planner_node)
    builder.add_node("account_lookup",      account_lookup_node)
    builder.add_node("financial_analysis",  financial_analysis_node)
    builder.add_node("goal_analysis",       goal_analysis_node)
    builder.add_node("risk_analysis",       risk_analysis_node)
    builder.add_node("document_retrieval",  document_retrieval_node)
    builder.add_node("recommendation",      recommendation_node)

    builder.set_entry_point("planner")

    builder.add_conditional_edges(
        "planner", _route_after_planner,
        {
            "financial_analysis": "financial_analysis",
            "account_lookup":     "account_lookup",
            "goal_analysis":      "goal_analysis",
            "risk_analysis":      "risk_analysis",
            "document_retrieval": "document_retrieval",
            "recommendation":     "recommendation",
        },
    )
    builder.add_conditional_edges(
        "account_lookup", _route_after_account_lookup,
        {
            "goal_analysis":      "goal_analysis",
            "risk_analysis":      "risk_analysis",
            "document_retrieval": "document_retrieval",
            "recommendation":     "recommendation",
        },
    )
    builder.add_conditional_edges(
        "financial_analysis", _route_after_financial,
        {
            "goal_analysis":      "goal_analysis",
            "risk_analysis":      "risk_analysis",
            "document_retrieval": "document_retrieval",
            "recommendation":     "recommendation",
        },
    )
    builder.add_conditional_edges(
        "goal_analysis", _route_after_goal,
        {
            "risk_analysis":      "risk_analysis",
            "document_retrieval": "document_retrieval",
            "recommendation":     "recommendation",
        },
    )
    builder.add_conditional_edges(
        "risk_analysis", _route_after_risk,
        {
            "document_retrieval": "document_retrieval",
            "recommendation":     "recommendation",
        },
    )
    builder.add_edge("document_retrieval", "recommendation")
    builder.add_edge("recommendation",     END)

    return builder.compile()


# ── Public helpers ────────────────────────────────────────────────────────────

def run_finpilot_graph(question: str) -> FinPilotState:
    """Run the full graph and return the final state."""
    graph = build_graph()
    initial_state: FinPilotState = {
        "user_question":             question,
        "needs_financial_analysis":  False,
        "needs_goal_analysis":       False,
        "needs_risk_analysis":       False,
        "needs_document_retrieval":  False,
        "needs_account_lookup":      False,
        "plan":                      "",
        "account_summary":           "",
        "financial_summary":         "",
        "goal_summary":              "",
        "risk_summary":              "",
        "document_context":          "",
        "recommendations":           "",
    }
    return graph.invoke(initial_state)


def stream_finpilot_graph(question: str):
    """Yield (node_name, partial_state_dict) as each node completes.

    Used by the Streamlit UI for live progress updates.
    """
    graph = build_graph()
    initial_state: FinPilotState = {
        "user_question":             question,
        "needs_financial_analysis":  False,
        "needs_goal_analysis":       False,
        "needs_risk_analysis":       False,
        "needs_document_retrieval":  False,
        "needs_account_lookup":      False,
        "plan":                      "",
        "account_summary":           "",
        "financial_summary":         "",
        "goal_summary":              "",
        "risk_summary":              "",
        "document_context":          "",
        "recommendations":           "",
    }
    for event in graph.stream(initial_state):
        for node_name, node_output in event.items():
            yield node_name, node_output
