"""Build a concise LLM-friendly financial summary from a transactions DataFrame."""
import pandas as pd

from database import get_account_summaries

# Categories that are NOT real spending — excluded from expense totals
_EXCLUDE_FROM_SPEND = {
    "Payroll",
    "Tax Refund",
    "Reimbursement",
    "Income / Deposit",
    "Transfer",
    "Credit Card Pay",
}

TOP_N_CATEGORIES = 6
TOP_N_MERCHANTS  = 8
TOP_N_EXPENSES   = 5


def _build_accounts_section(df: pd.DataFrame) -> list[str]:
    """Build an 'ACCOUNTS ON FILE' section from account_summaries + transactions.

    Pulls cover-page data (balance, credit limit, APR, due date) from the
    account_summaries table so Claude can answer account-identity questions
    like 'which credit card are you looking at?' precisely.
    """
    lines = ["=== ACCOUNTS ON FILE ==="]

    try:
        summaries = get_account_summaries()
    except Exception:
        summaries = pd.DataFrame()

    has_account_col = "account_name" in df.columns and df["account_name"].notna().any()

    covered: set[str] = set()

    if not summaries.empty:
        for idx, row in summaries.iterrows():
            acct_label = f"{row['account_name']}  [{row['account_type']}]"
            lines.append(f"\n  Account {idx + 1}: {acct_label}")
            covered.add(row["account_name"])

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

            if has_account_col:
                n = (df["account_name"] == row["account_name"]).sum()
                if n:
                    lines.append(f"    Transactions    : {n} on file")

    # Also surface accounts that have transactions but no summary row.
    # This covers statements imported before account_summaries existed.
    if has_account_col:
        offset = len(covered)
        for acct_name, grp in df.groupby("account_name"):
            if acct_name in covered:
                continue
            acct_type = grp["account_type"].iloc[0] if "account_type" in grp.columns else "unknown"
            offset += 1
            lines.append(
                f"\n  Account {offset}: {acct_name}  [{acct_type}]"
                f"  — {len(grp)} transactions (no cover-page summary)"
            )

    if not covered and not has_account_col:
        lines.append("  No account information available.")

    return lines


def build_financial_context(df: pd.DataFrame) -> str:
    """Return an LLM-optimised text summary of the transactions DataFrame."""
    if df.empty:
        return "No transaction data available."

    df = df.copy()
    df["month"] = df["date"].dt.to_period("M").astype(str)

    # Slices used throughout
    expenses_raw = df[df["amount"] < 0].copy()
    expenses_raw["spend"] = expenses_raw["amount"].abs()
    expenses = expenses_raw[~expenses_raw["category"].isin(_EXCLUDE_FROM_SPEND)]

    payroll_amt      = df[df["category"] == "Payroll"]["amount"].sum()
    tax_refund_amt   = df[df["category"] == "Tax Refund"]["amount"].sum()
    reimburse_amt    = df[df["category"] == "Reimbursement"]["amount"].sum()
    transfer_in_amt  = df[(df["category"] == "Transfer") & (df["amount"] > 0)]["amount"].sum()
    transfer_out_amt = df[(df["category"] == "Transfer") & (df["amount"] < 0)]["amount"].abs().sum()
    transfer_net     = transfer_in_amt - transfer_out_amt
    total_spend      = expenses["spend"].sum()

    date_min = df["date"].min().strftime("%Y-%m-%d")
    date_max = df["date"].max().strftime("%Y-%m-%d")

    lines: list[str] = []

    # ── Accounts on file (always first so Claude can answer identity questions) ─
    lines += _build_accounts_section(df)
    lines.append("")

    # ── Financial Summary (top-level, one glance) ─────────────────────────────
    lines += [
        "=== FINANCIAL SUMMARY ===",
        f"Period:               {date_min} to {date_max}",
        f"Total transactions:   {len(df)}",
        "",
        "NOTE: Each row below is a separate category. "
        "Transfers are internal account movements — NOT income.",
        "",
        f"  Payroll Income:     ${payroll_amt:>10,.2f}  (wages from employer)",
        f"  Tax Refunds:        ${tax_refund_amt:>10,.2f}  (government refunds, not earnings)",
        f"  Reimbursements:     ${reimburse_amt:>10,.2f}  (money returned, not earnings)",
        f"  Transfers (net):    ${transfer_net:>+10,.2f}  (internal moves between accounts — NOT income)",
        f"  Total Expenses:     ${total_spend:>10,.2f}  (actual spending, {len(expenses)} transactions)",
    ]

    # ── Payroll Income ────────────────────────────────────────────────────────
    payroll_rows = df[df["category"] == "Payroll"]
    lines += ["", "--- PAYROLL INCOME ---",
              "These are employer wages deposited directly. This is true earned income."]
    if payroll_rows.empty:
        lines.append("  No payroll transactions found.")
    else:
        for _, row in payroll_rows.sort_values("date").iterrows():
            lines.append(
                f"  {row['date'].strftime('%Y-%m-%d')}  {row['description'][:40]:<40}  ${row['amount']:>10,.2f}"
            )
        lines.append(f"  {'TOTAL':<52}  ${payroll_amt:>10,.2f}")

    # ── Transfers ─────────────────────────────────────────────────────────────
    transfer_rows = df[df["category"] == "Transfer"]
    lines += [
        "",
        "--- TRANSFERS (NOT INCOME) ---",
        "These are movements between accounts (savings, checking, etc.).",
        "They do NOT represent new money earned — do not count as income.",
        f"  Transfers in:   ${transfer_in_amt:>10,.2f}",
        f"  Transfers out:  ${transfer_out_amt:>10,.2f}",
        f"  Net:            ${transfer_net:>+10,.2f}",
    ]
    if not transfer_rows.empty:
        lines.append("  Transactions:")
        for _, row in transfer_rows.sort_values("date").iterrows():
            lines.append(
                f"    {row['date'].strftime('%Y-%m-%d')}  {row['description'][:40]:<40}  ${row['amount']:>10,.2f}"
            )

    # ── Tax Refunds ───────────────────────────────────────────────────────────
    tax_rows = df[df["category"] == "Tax Refund"]
    lines += [
        "",
        "--- TAX REFUNDS ---",
        "Government tax refunds. This is overpaid tax returned — not regular income.",
    ]
    if tax_rows.empty:
        lines.append("  No tax refund transactions found.")
    else:
        for _, row in tax_rows.sort_values("date").iterrows():
            lines.append(
                f"  {row['date'].strftime('%Y-%m-%d')}  {row['description'][:40]:<40}  ${row['amount']:>10,.2f}"
            )
        lines.append(f"  {'TOTAL':<52}  ${tax_refund_amt:>10,.2f}")

    # ── Reimbursements ────────────────────────────────────────────────────────
    reimburse_rows = df[df["category"] == "Reimbursement"]
    if not reimburse_rows.empty:
        lines += [
            "",
            "--- REIMBURSEMENTS ---",
            "Money returned for expenses paid on behalf of others — not income.",
        ]
        for _, row in reimburse_rows.sort_values("date").iterrows():
            lines.append(
                f"  {row['date'].strftime('%Y-%m-%d')}  {row['description'][:40]:<40}  ${row['amount']:>10,.2f}"
            )
        lines.append(f"  {'TOTAL':<52}  ${reimburse_amt:>10,.2f}")

    # ── Expenses ──────────────────────────────────────────────────────────────
    lines += [
        "",
        "--- EXPENSES ---",
        f"Total spending: ${total_spend:,.2f} across {len(expenses)} transactions.",
        "(Excludes payroll, tax refunds, reimbursements, transfers, and credit card payments.)",
    ]

    # By category
    lines += ["", f"Top {TOP_N_CATEGORIES} spending categories:"]
    cat_totals = (
        expenses.groupby("category")["spend"]
        .sum()
        .sort_values(ascending=False)
        .head(TOP_N_CATEGORIES)
    )
    for cat, amt in cat_totals.items():
        pct = amt / total_spend * 100 if total_spend else 0
        lines.append(f"  {cat:<24} ${amt:>9,.2f}  ({pct:.1f}%)")

    # By merchant
    lines += ["", f"Top {TOP_N_MERCHANTS} merchants by total spend:"]
    merchant_totals = (
        expenses.groupby("description")["spend"]
        .sum()
        .sort_values(ascending=False)
        .head(TOP_N_MERCHANTS)
    )
    for merchant, amt in merchant_totals.items():
        lines.append(f"  {merchant[:42]:<42} ${amt:>9,.2f}")

    # Largest individual transactions
    lines += ["", f"Top {TOP_N_EXPENSES} largest individual expenses:"]
    for _, row in expenses.nlargest(TOP_N_EXPENSES, "spend").iterrows():
        lines.append(
            f"  {row['date'].strftime('%Y-%m-%d')}  {row['description'][:35]:<35}"
            f"  {row['category']:<20}  ${row['spend']:>9,.2f}"
        )

    # ── Monthly Spending ──────────────────────────────────────────────────────
    lines += ["", "--- MONTHLY SPENDING ---"]
    monthly = expenses.groupby("month")["spend"].sum().sort_index()
    if not monthly.empty:
        avg_monthly  = monthly.mean()
        high_month   = monthly.idxmax()
        low_month    = monthly.idxmin()
        lines += [
            f"  Average monthly:  ${avg_monthly:>10,.2f}",
            f"  Highest month:    {high_month}   ${monthly[high_month]:,.2f}",
            f"  Lowest month:     {low_month}   ${monthly[low_month]:,.2f}",
            "",
            "  Month-by-month:",
        ]
        for month, amt in monthly.items():
            lines.append(f"    {month}   ${amt:>9,.2f}")

    return "\n".join(lines)
