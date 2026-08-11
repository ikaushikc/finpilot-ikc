"""Generate a structured Markdown financial review and save it to reports/."""
from datetime import date
from pathlib import Path

import pandas as pd

from context_builder import build_financial_context
from finance_agent import ask_finpilot
from health_score import calculate_health_score

REPORTS_DIR = Path(__file__).parent.parent / "reports"

_REVIEW_PROMPT = """\
You are a personal finance coach. Using only the financial data provided, \
generate a structured personal financial review in Markdown format.

Include exactly these six sections in this order:

## Executive Summary
2-4 sentences: total payroll income, total expenses, net cash flow, and one-line \
overall assessment.

## Financial Health
Assess income stability, expense-to-income ratio, recurring obligations, and \
savings behaviour. Use specific dollar amounts from the data.

## Wins
3-5 bullet points highlighting positive financial behaviours or outcomes. \
Be specific — include amounts and categories.

## Risks
3-5 bullet points identifying overspending areas, red flags, or financial \
vulnerabilities. Be direct and specific.

## Recommendations
5 actionable steps ranked by impact (highest first). Name the target category \
and suggest a specific dollar amount or percentage change for each step.

## Next 30 Day Action Plan
A numbered checklist of 5-7 concrete tasks the person can do within the next \
30 days to improve their financial position. Each task must be specific, \
measurable, and achievable within 30 days.

Rules:
- Use only numbers present in the data. Do not invent figures.
- Write in second person ("you", "your").
- Output must be valid Markdown.
- Do not add extra sections or change section titles.\
"""


def _health_score_md(df: pd.DataFrame) -> str:
    """Build a Markdown snapshot of the health score to embed in the report."""
    h = calculate_health_score(df)
    lines = [
        "## Financial Health Score",
        "",
        f"**{h['total']} / 100 — {h['grade']}**",
        "",
        "| Component | Score | Max |",
        "|---|---|---|",
    ]
    for c in h["components"]:
        lines.append(f"| {c['name']} | {c['score']} | {c['max']} |")
    lines += ["", "---", ""]
    return "\n".join(lines)


def generate_financial_review(df: pd.DataFrame) -> tuple[str, Path]:
    """
    Build a financial review from df, save it, and return (report_text, file_path).

    The saved file includes:
      - Dated header
      - Financial Health Score snapshot (calculated at generation time)
      - Claude-generated review body (6 sections)

    Parameters
    ----------
    df : pd.DataFrame
        Full transactions DataFrame from get_transactions_df().

    Returns
    -------
    report_text : str
        Full Markdown report text.
    file_path : Path
        Absolute path to the saved .md file.
    """
    context = build_financial_context(df)
    body = ask_finpilot(_REVIEW_PROMPT, context)

    today = date.today()
    header = (
        f"# FinPilot Financial Review\n"
        f"**Generated:** {today.strftime('%B %d, %Y')}\n\n"
        f"---\n\n"
    )
    score_section = _health_score_md(df)
    report_text = header + score_section + body

    REPORTS_DIR.mkdir(exist_ok=True)
    file_path = REPORTS_DIR / f"financial_review_{today.strftime('%Y_%m_%d')}.md"
    file_path.write_text(report_text, encoding="utf-8")

    return report_text, file_path
