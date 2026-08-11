"""Generate a structured Markdown financial review using Claude."""
from datetime import date
from pathlib import Path

import pandas as pd

from context_builder import build_financial_context
from finance_agent import ask_finpilot

REPORTS_DIR = Path(__file__).parent.parent / "reports"

_REVIEW_PROMPT = """\
Generate a comprehensive personal financial review in Markdown format.
Use exactly these five sections — no extras, no reordering:

## Executive Summary
3-5 sentences covering total income, total spending, net cash flow, and overall financial posture.

## Financial Health
Assess income stability, expense-to-income ratio, savings behaviour, and recurring obligations.
Include specific dollar amounts from the data.

## Wins
3-5 bullet points highlighting positive financial behaviours or outcomes.
Be specific — name categories and amounts.

## Risks
3-5 bullet points identifying red flags, over-spending areas, or financial vulnerabilities.
Be direct and specific.

## Recommendations
5-6 actionable steps ranked by impact, highest first.
Name target categories, suggest specific dollar amounts or percentage adjustments where possible.

Rules:
- Use only numbers present in the data. Do not invent figures.
- Write in second person ("you", "your").
- Keep each section concise — bullet points preferred over paragraphs where appropriate.
- Format must be valid Markdown."""


def generate_financial_review(df: pd.DataFrame) -> str:
    """
    Build a full financial review from df, save to reports/, and return the text.
    Filename: reports/financial_review_YYYY_MM_DD.md
    """
    context = build_financial_context(df)
    body = ask_finpilot(_REVIEW_PROMPT, context)

    today = date.today()
    header = (
        f"# FinPilot Financial Review\n"
        f"**Generated:** {today.strftime('%B %d, %Y')}\n\n"
        f"---\n\n"
    )
    report = header + body

    REPORTS_DIR.mkdir(exist_ok=True)
    filename = f"financial_review_{today.strftime('%Y_%m_%d')}.md"
    (REPORTS_DIR / filename).write_text(report, encoding="utf-8")

    return report
