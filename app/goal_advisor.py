"""AI-powered goal forecasting using Claude."""
import pandas as pd

from finance_agent import ask_finpilot

_ADVISOR_PROMPT = """\
You are a financial coach reviewing a client's savings goals.

For EVERY goal listed in the data, provide an analysis using this exact format
(repeat the block once per goal, separated by ---):

[Goal Name]
Status: <On Track|At Risk|Behind Schedule|Completed>

Reason:
<1-2 sentences citing specific numbers: current amount, required monthly rate, \
months remaining, or target date>

Risk:
<Low|Medium|High>

Recommendation:
<One specific, actionable sentence the client can act on immediately>

---

Rules:
- Analyse every goal — do not skip any.
- Status must be exactly one of: On Track / At Risk / Behind Schedule / Completed.
- Risk must be exactly one of: Low / Medium / High.
- Cite actual figures from the data in the Reason field.
- Do not add any text before the first goal or after the last ---.\
"""


def _build_goals_context(df: pd.DataFrame) -> str:
    """Serialise the goals DataFrame into a readable text block for Claude."""
    if df.empty:
        return "No goals recorded."

    lines = ["CURRENT SAVINGS GOALS", ""]
    for _, row in df.iterrows():
        remaining = row["target_amount"] - row["current_amount"]
        lines += [
            f"Goal: {row['goal_name']}",
            f"  Type:                 {row['goal_type']}",
            f"  Target:               ${row['target_amount']:,.2f}",
            f"  Current:              ${row['current_amount']:,.2f}",
            f"  Remaining:            ${remaining:,.2f}",
            f"  Progress:             {row['progress_pct']:.1f}%",
            f"  Monthly Contribution: ${row['monthly_contribution']:,.2f}",
            f"  Target Date:          {row['target_date'] or 'Not set'}",
            f"  Est. Months to Goal:  {row['months_to_goal'] or 'N/A'}",
            f"  Rule-based Status:    {row['health_status']}",
            f"  Record Status:        {row['status']}",
            "",
        ]
    return "\n".join(lines)


def analyze_goals(df: pd.DataFrame) -> str:
    """
    Send all goals to Claude and return a formatted analysis string.

    The output contains one block per goal in the format:
      [Goal Name]
      Status: ...
      Reason: ...
      Risk: ...
      Recommendation: ...
      ---
    """
    context = _build_goals_context(df)
    return ask_finpilot(_ADVISOR_PROMPT, context)
