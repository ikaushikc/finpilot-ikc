"""Chase account-type detector — keyword matching, no LLM required.

Reads the first page(s) of a PDF and returns the account type, product
name, and last-4 account digits.  Detection is based on product names that
Chase prints prominently on every statement header.

Products are matched most-specific-first so "Freedom Unlimited" cannot be
shadowed by a later "Freedom" rule, and credit-card checks run before
"checking" checks to prevent the substring "checking" inside an unrelated
sentence from triggering the wrong branch.
"""

import re

# ── Credit card product table ─────────────────────────────────────────────────
# Ordered most-specific → least-specific to avoid substring shadowing.
_CARD_PRODUCTS = [
    ("sapphire reserve",        "Chase Sapphire Reserve"),
    ("sapphire preferred",      "Chase Sapphire Preferred"),
    ("freedom unlimited",       "Chase Freedom Unlimited"),
    ("freedom flex",            "Chase Freedom Flex"),
    ("freedom rise",            "Chase Freedom Rise"),
    ("freedom",                 "Chase Freedom"),
    ("slate edge",              "Chase Slate Edge"),
    ("ink business preferred",  "Chase Ink Business Preferred"),
    ("ink business cash",       "Chase Ink Business Cash"),
    ("ink business unlimited",  "Chase Ink Business Unlimited"),
    ("ink business",            "Chase Ink Business"),
    ("amazon prime rewards",    "Amazon Prime Rewards Visa"),
    ("prime visa",              "Amazon Prime Rewards Visa"),
    ("united explorer",         "Chase United Explorer"),
    ("united gateway",          "Chase United Gateway"),
    ("marriott bonvoy",         "Chase Marriott Bonvoy"),
    ("world of hyatt",          "Chase World of Hyatt"),
    ("southwest rapid rewards", "Chase Southwest Rapid Rewards"),
]

_CHECKING_KEYWORDS = [
    "total checking",
    "premier plus checking",
    "secure banking",
    "secure checking",
    "better banking",
]

_SAVINGS_KEYWORDS = [
    "premier savings",
    "chase savings",       # after "premier savings" to catch both
]

_INVESTMENT_KEYWORDS = [
    "self-directed investing",
    "j.p. morgan self-directed",
    "j.p. morgan investing",
    "chase investment services",
    "you invest",
]

# ── Last-4 digit extraction ────────────────────────────────────────────────────
_LAST4_PATTERNS = [
    re.compile(r"account\s+number\s+ending\s+in\s+(\d{4})", re.I),
    re.compile(r"account\s+number[:\s]+[x*\.]{3,}\s*(\d{4})", re.I),
    re.compile(r"ending\s+in\s+(\d{4})", re.I),
    re.compile(r"\.{3,}(\d{4})"),
    re.compile(r"\*{3,}(\d{4})"),
]


def _find_last4(text: str) -> str | None:
    # Normalize whitespace so patterns like "ending\nin 1234" still match.
    sample = re.sub(r"\s+", " ", text[:4000])
    for pattern in _LAST4_PATTERNS:
        m = pattern.search(sample)
        if m:
            return m.group(1)
    return None


def detect_account_info(text: str) -> dict:
    """Detect account type and product name from Chase PDF text.

    Parameters
    ----------
    text : str
        Full extracted text, or at minimum the first 3000 characters
        (the account header is always on page 1).

    Returns
    -------
    dict
        account_type  "checking" | "savings" | "credit_card" |
                      "investment" | "unknown"
        account_name  Human-readable product name, e.g.
                      "Chase Sapphire Reserve (...1234)"
        account_last4 Last 4 digits of the account number, or None.
        confidence    "high" (exact product name found) |
                      "medium" (generic keyword matched) |
                      "low"  (no match)
        skip          True for investment accounts — caller should skip
                      transaction parsing entirely.
    """
    # Normalize whitespace so "Sapphire\nReserve" matches "sapphire reserve".
    # pdfplumber frequently breaks multi-word product names across lines.
    tl      = re.sub(r"\s+", " ", text.lower())
    last4   = _find_last4(text)
    suffix  = f" (...{last4})" if last4 else ""

    # ── Credit cards ──────────────────────────────────────────────────────────
    # Must run before checking because some card names contain the word
    # "checking" in surrounding boilerplate text.
    for keyword, display_name in _CARD_PRODUCTS:
        if keyword in tl:
            return {
                "account_type":  "credit_card",
                "account_name":  f"{display_name}{suffix}",
                "account_last4": last4,
                "confidence":    "high",
                "skip":          False,
            }

    # ── Investment (skip — no transaction parsing) ────────────────────────────
    if any(k in tl for k in _INVESTMENT_KEYWORDS):
        return {
            "account_type":  "investment",
            "account_name":  f"Chase Investment{suffix}",
            "account_last4": last4,
            "confidence":    "high",
            "skip":          True,
        }

    # ── Checking ──────────────────────────────────────────────────────────────
    if any(k in tl for k in _CHECKING_KEYWORDS):
        m = re.search(
            r"(chase\s+(?:total|premier plus|secure|better)\s+\S+)",
            text, re.I,
        )
        name = m.group(1).strip() if m else "Chase Checking"
        return {
            "account_type":  "checking",
            "account_name":  f"{name}{suffix}",
            "account_last4": last4,
            "confidence":    "high" if m else "medium",
            "skip":          False,
        }

    # ── Savings ───────────────────────────────────────────────────────────────
    if any(k in tl for k in _SAVINGS_KEYWORDS):
        m = re.search(r"(chase\s+(?:premier\s+)?savings\S*)", text, re.I)
        name = m.group(1).strip() if m else "Chase Savings"
        return {
            "account_type":  "savings",
            "account_name":  f"{name}{suffix}",
            "account_last4": last4,
            "confidence":    "high" if m else "medium",
            "skip":          False,
        }

    # ── Generic "checking account" / "savings account" fallback ──────────────
    if "checking account" in tl:
        return {
            "account_type":  "checking",
            "account_name":  f"Chase Checking{suffix}",
            "account_last4": last4,
            "confidence":    "medium",
            "skip":          False,
        }
    if "savings account" in tl:
        return {
            "account_type":  "savings",
            "account_name":  f"Chase Savings{suffix}",
            "account_last4": last4,
            "confidence":    "medium",
            "skip":          False,
        }

    # ── Unknown ───────────────────────────────────────────────────────────────
    return {
        "account_type":  "unknown",
        "account_name":  f"Unknown Account{suffix}",
        "account_last4": last4,
        "confidence":    "low",
        "skip":          False,
    }
