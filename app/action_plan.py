"""Generate a prioritised 30-day financial action plan using Claude."""
import pandas as pd

from context_builder import build_financial_context
from finance_agent import ask_finpilot

_ACTION_PLAN_PROMPT = """\
You are a financial coach reviewing a client's personal finances.

Based on the financial data provided, create a Next 30 Day Action Plan.

Rules:
1. Give EXACTLY 5 actions — no more, no less.
2. Order actions by impact: highest impact first.
3. Every action must reference at least one actual spending category or \
transaction from the data.
4. Every "Why" must cite a specific number from the data (amount, ratio, \
count, or date).
5. Every "Expected Benefit" must include a concrete estimate \
(dollar amount, percentage, or measurable outcome).
6. Assign Priority as exactly one of: High / Medium / Low.
   Use High for the top 2, Medium for actions 3–4, Low for action 5.

Output format — repeat this block exactly 5 times, with a blank line between each:

Priority: <High|Medium|Low>
Action: <specific, actionable step — start with a verb>
Why: <cite the exact figure from the data that justifies this action>
Expected Benefit: <quantified estimate of the improvement>

Do not add headings, intros, conclusions, or any other text outside the 5 blocks.\
"""


def generate_action_plan(df: pd.DataFrame) -> str:
    """
    Analyse df and return a 30-day action plan as a plain-text string.

    The output contains exactly 5 Priority/Action/Why/Expected Benefit blocks,
    ready to be rendered with st.markdown() or _render_md().
    """
    context = build_financial_context(df)
    return ask_finpilot(_ACTION_PLAN_PROMPT, context)
