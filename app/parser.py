"""Chase bank statement PDF parser."""
import re
from pathlib import Path
from datetime import datetime
import pdfplumber
import pandas as pd

from account_detector import detect_account_info


CATEGORY_RULES = [
    ("Rent / Housing",    re.compile(r"bilt|rent|mortgage|hoa", re.I)),
    ("Auto",              re.compile(r"honda|autozone|jiffy|car wash|parking|toll|exxon|shell|bp |chevron|mobil|speedway|marathon|meijer gas|gas station", re.I)),
    ("Groceries",         re.compile(r"kroger|meijer|whole foods|trader joe|aldi|costco|sam'?s club|walmart|target|food|grocery|market", re.I)),
    ("Utilities",         re.compile(r"consumers energy|xfinity|comcast|at&t|verizon|tmobile|t-mobile|internet|electric|water|gas bill|energybill", re.I)),
    ("Credit Card Pay",   re.compile(r"payment to chase card|chase card ending", re.I)),
    ("Payroll",           re.compile(r"lear corp|payroll ppd", re.I)),
    ("Tax Refund",        re.compile(r"stateofmichigan income tax|income tax", re.I)),
    ("Reimbursement",     re.compile(r"zelle payment from", re.I)),
    ("Transfer",          re.compile(r"online transfer|zelle payment to|odp transfer", re.I)),
    ("Income / Deposit",  re.compile(r"direct deposit|deposit|refund|credit|cashback", re.I)),
    ("ATM / Cash",        re.compile(r"atm withdrawal|cash withdrawal", re.I)),
    ("Subscriptions",     re.compile(r"apple\.com/bill|netflix|spotify|hulu|disney|youtube|microsoft|adobe|google|icloud", re.I)),
    ("Dining",            re.compile(r"restaurant|mcdonald|burger|pizza|doordash|grubhub|uber eats|chipotle|panera|subway|starbucks|dunkin|taco bell|chick-fil", re.I)),
    ("Shopping",          re.compile(r"amazon|amzn|apple|best buy|walmart|target|ebay|etsy|shop", re.I)),
    ("Health",            re.compile(r"pharmacy|cvs|walgreen|rite aid|medical|dental|doctor|hospital|health|insurance", re.I)),
    ("Travel",            re.compile(r"airline|delta|american air|united|southwest|hotel|marriott|hilton|airbnb|expedia|lyft|uber", re.I)),
]

DATE_RE = re.compile(
    r"^(\d{1,2}/\d{1,2})\s+(.+?)\s+(-?\$?[\d,]+\.\d{2})\s+\$?[\d,]+\.\d{2}\s*$"
)
ALT_DATE_RE = re.compile(
    r"^(\d{1,2}/\d{1,2})\s+(.+?)\s+(-?[\d,]+\.\d{2})$"
)


def _categorize(description: str) -> str:
    for name, pattern in CATEGORY_RULES:
        if pattern.search(description):
            return name
    return "Other"


def _parse_amount(raw: str) -> float:
    return float(raw.replace("$", "").replace(",", ""))


def _extract_statement_period(text: str):
    """Return (start_date, end_date) strings from statement header or None."""
    m = re.search(r"(\w+ \d+,?\s*\d{4})\s*through\s*(\w+ \d+,?\s*\d{4})", text, re.I)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return None, None


def _parse_decimal(raw: str | None) -> float | None:
    if not raw:
        return None
    try:
        return float(raw.replace(",", "").replace("$", "").strip())
    except ValueError:
        return None


def _extract_account_summary(
    full_text: str,
    account_info: dict,
    statement_date: str | None,
    source_file: str,
) -> dict:
    """Extract cover-page summary fields from the statement text.

    Returns a dict ready to pass directly to save_account_summary().
    Fields that cannot be found are None — partial data is still saved.
    """
    t  = full_text
    tl = t.lower()

    summary = {
        "account_name":      account_info["account_name"],
        "account_type":      account_info["account_type"],
        "account_last4":     account_info["account_last4"],
        "statement_date":    statement_date,
        "balance":           None,
        "available_balance": None,
        "credit_limit":      None,
        "minimum_payment":   None,
        "payment_due_date":  None,
        "apr":               None,
        "source_file":       source_file,
    }

    acc_type = account_info["account_type"]

    if acc_type in ("checking", "savings"):
        # Ending balance
        m = re.search(r"ending balance\s*\$?([\d,]+\.\d{2})", t, re.I)
        summary["balance"] = _parse_decimal(m.group(1)) if m else None

        # Available balance
        m = re.search(r"available balance\s*\$?([\d,]+\.\d{2})", t, re.I)
        summary["available_balance"] = _parse_decimal(m.group(1)) if m else None

        # APY (savings) — store in apr field
        m = re.search(r"annual percentage yield[^\n%]{0,60}?(\d+\.\d+)%", t, re.I)
        summary["apr"] = _parse_decimal(m.group(1)) if m else None

    elif acc_type == "credit_card":
        # New Balance
        m = re.search(r"new balance\s*\$?([\d,]+\.\d{2})", t, re.I)
        summary["balance"] = _parse_decimal(m.group(1)) if m else None

        # Available Credit
        m = re.search(r"available credit\s*\$?([\d,]+(?:\.\d{2})?)", t, re.I)
        summary["available_balance"] = _parse_decimal(m.group(1)) if m else None

        # Credit Limit
        m = re.search(r"(?:total\s+)?credit limit\s*:?\s*\$?([\d,]+(?:\.\d{2})?)", t, re.I)
        summary["credit_limit"] = _parse_decimal(m.group(1)) if m else None

        # Minimum Payment Due
        m = re.search(r"minimum payment due\s*\$?([\d,]+\.\d{2})", t, re.I)
        summary["minimum_payment"] = _parse_decimal(m.group(1)) if m else None

        # Payment Due Date
        m = re.search(r"payment due date\s*(\d{2}/\d{2}/\d{4})", t, re.I)
        summary["payment_due_date"] = m.group(1) if m else None

        # APR — try purchase APR, then variable APR, then any APR
        for pattern in [
            r"purchase apr[^\n%]{0,50}?(\d+\.\d+)%",
            r"variable apr[^\n%]{0,50}?(\d+\.\d+)%",
            r"\bapr\b[^\n%]{0,30}?(\d+\.\d+)%",
        ]:
            m = re.search(pattern, t, re.I)
            if m:
                summary["apr"] = _parse_decimal(m.group(1))
                break

    return summary


def parse_pdf(path: Path) -> tuple[pd.DataFrame, dict]:
    """Parse a Chase statement PDF.

    Returns
    -------
    (df, account_summary)
        df               — transactions DataFrame with account_type /
                           account_name columns. Empty if the account type
                           is investment (skip=True) or no transactions found.
        account_summary  — dict of cover-page values (balance, credit limit,
                           APR, etc.) ready for save_account_summary().
                           Always returned even when df is empty.
    """
    full_text_pages: list[str] = []

    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            full_text_pages.append(page.extract_text() or "")

    full_text = "\n".join(full_text_pages)

    # ── Account detection ─────────────────────────────────────────────────────
    account_info = detect_account_info(full_text[:5000])

    _, end_date_str = _extract_statement_period(full_text)

    # Normalise statement end date to YYYY-MM-DD for storage
    statement_date: str | None = None
    stmt_year: int | None = None
    if end_date_str:
        for fmt in ("%B %d, %Y", "%B %d %Y", "%b %d, %Y", "%b %d %Y"):
            try:
                dt = datetime.strptime(end_date_str, fmt)
                stmt_year     = dt.year
                statement_date = dt.strftime("%Y-%m-%d")
                break
            except ValueError:
                pass
    if not stmt_year:
        m = re.search(r"(\d{4})", path.stem)
        stmt_year = int(m.group(1)) if m else datetime.now().year

    # ── Build account summary (always, even if we skip transactions) ──────────
    account_summary = _extract_account_summary(
        full_text, account_info, statement_date, path.name
    )

    # ── Skip transaction parsing for investment accounts ──────────────────────
    if account_info["skip"]:
        empty = pd.DataFrame(
            columns=["date", "description", "amount", "category",
                     "source_file", "account_type", "account_name"]
        )
        return empty, account_summary

    # ── Parse transactions ────────────────────────────────────────────────────
    rows: list[dict] = []
    in_detail = False

    for line in full_text.splitlines():
        line = line.strip()
        if "*start*transaction detail" in line.lower():
            in_detail = True
            continue
        if "*end*transaction detail" in line.lower():
            in_detail = False
            continue
        if not in_detail:
            continue

        if re.match(
            r"^(date|description|amount|balance|\(continued\)|beginning balance"
            r"|ending balance|transaction detail|page of|\*)",
            line, re.I,
        ):
            continue
        if not line:
            continue

        m = DATE_RE.match(line) or ALT_DATE_RE.match(line)
        if not m:
            continue

        date_str, description, amount_str = (
            m.group(1), m.group(2).strip(), m.group(3)
        )
        amount = _parse_amount(amount_str)

        try:
            txn_date = datetime.strptime(f"{date_str}/{stmt_year}", "%m/%d/%Y")
        except ValueError:
            continue

        rows.append({
            "date":         txn_date,
            "description":  description,
            "amount":       amount,
            "category":     _categorize(description),
            "source_file":  path.name,
            "account_type": account_info["account_type"],
            "account_name": account_info["account_name"],
        })

    df = pd.DataFrame(rows)
    return df, account_summary


def load_all_statements(data_dir: Path) -> tuple[pd.DataFrame, list[dict]]:
    """Load all PDFs in data_dir and return combined transactions + summaries.

    Returns
    -------
    (combined_df, summaries)
        combined_df  — all transactions across all files, sorted by date.
        summaries    — one account_summary dict per file.
    """
    dfs: list[pd.DataFrame] = []
    summaries: list[dict]   = []

    for pdf_path in sorted(data_dir.glob("*.pdf")):
        df, summary = parse_pdf(pdf_path)
        summaries.append(summary)
        if not df.empty:
            dfs.append(df)

    empty_cols = [
        "date", "description", "amount", "category",
        "source_file", "account_type", "account_name",
    ]
    if not dfs:
        return pd.DataFrame(columns=empty_cols), summaries

    combined = pd.concat(dfs, ignore_index=True)
    combined.sort_values("date", inplace=True)
    combined.reset_index(drop=True, inplace=True)
    return combined, summaries
