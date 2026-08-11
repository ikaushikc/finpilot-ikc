"""Financial health score — four components, 25 pts each, 100 pt total."""
import pandas as pd

_EXCLUDE_FROM_SPEND = {
    "Payroll", "Tax Refund", "Reimbursement", "Income / Deposit",
    "Transfer", "Credit Card Pay",
}


# ── Component scorers ─────────────────────────────────────────────────────────

def _income_stability(df: pd.DataFrame) -> tuple[int, str]:
    payroll = df[df["category"] == "Payroll"]
    if payroll.empty:
        return 0, "No payroll income detected"

    score = 10  # payroll exists

    # Regularity: expect ~2 deposits per month
    months = df["date"].dt.to_period("M").nunique()
    expected = months * 2
    regularity = min(len(payroll) / expected, 1.0) if expected else 0
    score += round(regularity * 10)

    # Amount consistency — exclude anomalies > 2× median (bonuses, back-pay)
    median_pay = payroll["amount"].median()
    regular_pays = payroll[payroll["amount"] <= median_pay * 2]["amount"]
    if len(regular_pays) >= 2:
        cv = regular_pays.std() / regular_pays.mean()
        if cv < 0.05:
            score += 5
        elif cv < 0.15:
            score += 3
        elif cv < 0.30:
            score += 1

    detail = (
        f"{len(payroll)} payroll deposits — "
        f"${payroll['amount'].sum():,.2f} total"
    )
    return min(score, 25), detail


def _savings_behavior(df: pd.DataFrame) -> tuple[int, str]:
    payroll_total = df[df["category"] == "Payroll"]["amount"].sum()
    if payroll_total == 0:
        return 0, "No payroll income to measure savings against"

    t_out = df[(df["category"] == "Transfer") & (df["amount"] < 0)]["amount"].abs().sum()
    t_in  = df[(df["category"] == "Transfer") & (df["amount"] > 0)]["amount"].sum()
    net   = t_out - t_in
    rate  = net / payroll_total

    if rate >= 0.30:
        base = 22
    elif rate >= 0.20:
        base = 19
    elif rate >= 0.10:
        base = 15
    elif rate >= 0.05:
        base = 10
    else:
        base = 4

    # Penalise excessive savings pull-backs
    pullbacks = len(df[(df["category"] == "Transfer") & (df["amount"] > 0)])
    if pullbacks > 6:
        base -= min((pullbacks - 6) // 2, 2)

    detail = f"Net saved: ${net:,.2f} ({rate:.1%} of payroll)"
    return min(max(base, 0), 25), detail


def _expense_control(df: pd.DataFrame) -> tuple[int, str]:
    payroll_total = df[df["category"] == "Payroll"]["amount"].sum()
    expenses = df[(df["amount"] < 0) & (~df["category"].isin(_EXCLUDE_FROM_SPEND))].copy()
    expenses["spend"] = expenses["amount"].abs()

    if payroll_total == 0 or expenses.empty:
        return 0, "Insufficient data"

    ratio = expenses["spend"].sum() / payroll_total

    if ratio <= 0.35:
        base = 23
    elif ratio <= 0.45:
        base = 21
    elif ratio <= 0.55:
        base = 17
    elif ratio <= 0.70:
        base = 13
    else:
        base = 7

    # Penalise monthly spend spikes (> 2× the monthly average)
    expenses["month"] = expenses["date"].dt.to_period("M")
    monthly = expenses.groupby("month")["spend"].sum()
    spikes = int((monthly > monthly.mean() * 2).sum())
    base -= spikes * 2

    detail = f"Expense ratio: {ratio:.1%} of payroll | {spikes} spike month(s)"
    return min(max(base, 0), 25), detail


def _risk_exposure(df: pd.DataFrame) -> tuple[int, str]:
    score = 25
    flags = []

    # Unexplained "Other" expenses
    other = df[(df["category"] == "Other") & (df["amount"] < 0)]["amount"].abs()
    if other.sum() > 3_000:
        score -= 3
        flags.append(f"High unexplained 'Other' (${other.sum():,.2f})")
    elif other.sum() > 1_000:
        score -= 1
        flags.append(f"Some unexplained expenses (${other.sum():,.2f})")

    # Single large unexplained transaction
    if not other.empty and other.max() > 2_000:
        score -= 2
        flags.append(f"Single unexplained transaction > $2,000 (${other.max():,.2f})")

    # International / remittance transfers
    intl = df["description"].str.contains(
        r"remitly|western union|wire transfer|moneygram", case=False, na=False
    )
    if intl.any():
        score -= 2
        flags.append("International remittances detected")

    # Monthly spending spikes — also a risk signal
    expenses = df[(df["amount"] < 0) & (~df["category"].isin(_EXCLUDE_FROM_SPEND))].copy()
    expenses["spend"] = expenses["amount"].abs()
    if not expenses.empty:
        monthly = expenses.assign(
            month=expenses["date"].dt.to_period("M")
        ).groupby("month")["spend"].sum()
        spikes = int((monthly > monthly.mean() * 2).sum())
        if spikes:
            score -= min(spikes, 2)
            flags.append(f"{spikes} spike spending month(s)")

    detail = " | ".join(flags) if flags else "No major risk factors identified"
    return max(score, 0), detail


# ── Public API ────────────────────────────────────────────────────────────────

def calculate_health_score(df: pd.DataFrame) -> dict:
    """
    Return a financial health score dict:
      {
        "total": int,          # 0-100
        "grade": str,          # "Excellent" / "Good" / "Fair" / "Needs Attention"
        "components": [
          {"name": str, "score": int, "max": 25, "detail": str}, ...
        ]
      }
    """
    inc_s, inc_d = _income_stability(df)
    sav_s, sav_d = _savings_behavior(df)
    exp_s, exp_d = _expense_control(df)
    rsk_s, rsk_d = _risk_exposure(df)

    total = inc_s + sav_s + exp_s + rsk_s

    if total >= 85:
        grade = "Excellent"
    elif total >= 70:
        grade = "Good"
    elif total >= 55:
        grade = "Fair"
    else:
        grade = "Needs Attention"

    return {
        "total": total,
        "grade": grade,
        "components": [
            {"name": "Income Stability",  "score": inc_s, "max": 25, "detail": inc_d},
            {"name": "Savings Behavior",  "score": sav_s, "max": 25, "detail": sav_d},
            {"name": "Expense Control",   "score": exp_s, "max": 25, "detail": exp_d},
            {"name": "Risk Exposure",     "score": rsk_s, "max": 25, "detail": rsk_d},
        ],
    }
