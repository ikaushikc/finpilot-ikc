"""Goals table — create, add, read, and update financial goals."""
import sqlite3
from datetime import date, datetime
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).parent.parent / "database" / "finpilot.db"

_VALID_STATUSES = {"active", "completed", "paused", "cancelled"}
_VALID_TYPES = {
    "Emergency Fund",
    "Savings",
    "Debt Payoff",
    "Investment",
    "Travel",
    "Home Purchase",
    "Vehicle",
    "Education",
    "Retirement",
    "Other",
}


def _get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# ── DDL ───────────────────────────────────────────────────────────────────────

def create_goals_table() -> None:
    """Create the goals table if it does not already exist."""
    conn = _get_conn()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS goals (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            goal_name           TEXT    NOT NULL,
            goal_type           TEXT    NOT NULL,
            target_amount       REAL    NOT NULL CHECK (target_amount > 0),
            current_amount      REAL    NOT NULL DEFAULT 0.0 CHECK (current_amount >= 0),
            target_date         TEXT,
            monthly_contribution REAL   DEFAULT 0.0 CHECK (monthly_contribution >= 0),
            status              TEXT    NOT NULL DEFAULT 'active',
            created_at          TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()


# ── Write ─────────────────────────────────────────────────────────────────────

def add_goal(
    goal_name: str,
    goal_type: str,
    target_amount: float,
    current_amount: float = 0.0,
    target_date: str | None = None,
    monthly_contribution: float = 0.0,
    status: str = "active",
) -> int:
    """
    Insert a new goal and return its id.

    Parameters
    ----------
    goal_name            : Human-readable label, e.g. "Emergency Fund 6-Month".
    goal_type            : One of the _VALID_TYPES values.
    target_amount        : Dollar amount to reach (must be > 0).
    current_amount       : Amount already saved toward this goal (default 0).
    target_date          : ISO date string "YYYY-MM-DD" or None.
    monthly_contribution : Planned monthly contribution in dollars.
    status               : "active" | "completed" | "paused" | "cancelled".

    Returns
    -------
    int : The auto-assigned id of the new row.
    """
    if target_amount <= 0:
        raise ValueError("target_amount must be greater than zero.")
    if current_amount < 0:
        raise ValueError("current_amount cannot be negative.")
    if monthly_contribution < 0:
        raise ValueError("monthly_contribution cannot be negative.")
    if status not in _VALID_STATUSES:
        raise ValueError(f"status must be one of {_VALID_STATUSES}.")

    conn = _get_conn()
    cur = conn.execute(
        """
        INSERT INTO goals
            (goal_name, goal_type, target_amount, current_amount,
             target_date, monthly_contribution, status)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            goal_name,
            goal_type,
            float(target_amount),
            float(current_amount),
            target_date,
            float(monthly_contribution),
            status,
        ),
    )
    conn.commit()
    goal_id = cur.lastrowid
    conn.close()
    return goal_id


# ── Read ──────────────────────────────────────────────────────────────────────

def get_goals(status: str | None = None) -> pd.DataFrame:
    """
    Return all goals as a DataFrame, optionally filtered by status.

    Adds two computed columns:
      progress_pct  : current_amount / target_amount * 100  (0–100+)
      months_to_goal: estimated months remaining at monthly_contribution rate.
                      None if contribution is zero or goal already reached.

    Parameters
    ----------
    status : Optional filter — "active" | "completed" | "paused" | "cancelled".
             Pass None to return all goals.
    """
    conn = _get_conn()
    query = "SELECT * FROM goals"
    params: tuple = ()
    if status:
        query += " WHERE status = ?"
        params = (status,)
    query += " ORDER BY created_at DESC"

    df = pd.read_sql_query(query, conn, params=params)
    conn.close()

    if df.empty:
        return df

    df["target_amount"]        = df["target_amount"].astype(float)
    df["current_amount"]       = df["current_amount"].astype(float)
    df["monthly_contribution"] = df["monthly_contribution"].astype(float)

    df["progress_pct"] = (
        df["current_amount"] / df["target_amount"] * 100
    ).clip(lower=0).round(1)

    remaining = df["target_amount"] - df["current_amount"]

    df["months_to_goal"] = df.apply(
        lambda r: (
            round(remaining[r.name] / r["monthly_contribution"], 1)
            if r["monthly_contribution"] > 0 and remaining[r.name] > 0
            else None
        ),
        axis=1,
    )

    df["health_status"] = df.apply(_compute_health_status, axis=1)

    return df


def _compute_health_status(row) -> str:
    """
    Rule-based goal health status.

    Compares the monthly contribution the user *is* making against the
    monthly contribution *required* to hit the target by the target date.

    Returns one of: On Track | At Risk | Behind Schedule |
                    Completed | Paused | Unknown
    """
    if row["status"] == "completed" or row["current_amount"] >= row["target_amount"]:
        return "Completed"
    if row["status"] in ("paused", "cancelled"):
        return "Paused"

    remaining = row["target_amount"] - row["current_amount"]

    if not row["target_date"]:
        return "Unknown"

    try:
        tdate = datetime.strptime(str(row["target_date"]), "%Y-%m-%d").date()
    except ValueError:
        return "Unknown"

    today = date.today()
    months_left = max(0, (tdate.year - today.year) * 12 + (tdate.month - today.month))

    if months_left == 0:
        return "Behind Schedule"

    required_monthly = remaining / months_left
    contribution = row["monthly_contribution"]

    if contribution == 0:
        return "Behind Schedule"
    if contribution >= required_monthly:
        return "On Track"
    if contribution >= required_monthly * 0.75:
        return "At Risk"
    return "Behind Schedule"


# ── Update ────────────────────────────────────────────────────────────────────

def update_goal_progress(
    goal_id: int,
    current_amount: float | None = None,
    monthly_contribution: float | None = None,
    status: str | None = None,
) -> bool:
    """
    Update one or more fields on an existing goal.

    Only the keyword arguments you pass are changed; omitted ones are left
    at their current values.

    Parameters
    ----------
    goal_id              : id of the goal to update.
    current_amount       : New saved-so-far amount (>= 0).
    monthly_contribution : New planned monthly contribution (>= 0).
    status               : New status string.

    Returns
    -------
    bool : True if a row was updated, False if the id was not found.
    """
    if current_amount is not None and current_amount < 0:
        raise ValueError("current_amount cannot be negative.")
    if monthly_contribution is not None and monthly_contribution < 0:
        raise ValueError("monthly_contribution cannot be negative.")
    if status is not None and status not in _VALID_STATUSES:
        raise ValueError(f"status must be one of {_VALID_STATUSES}.")

    fields, values = [], []
    if current_amount is not None:
        fields.append("current_amount = ?")
        values.append(float(current_amount))
    if monthly_contribution is not None:
        fields.append("monthly_contribution = ?")
        values.append(float(monthly_contribution))
    if status is not None:
        fields.append("status = ?")
        values.append(status)

    if not fields:
        return False

    values.append(goal_id)
    conn = _get_conn()
    cur = conn.execute(
        f"UPDATE goals SET {', '.join(fields)} WHERE id = ?",
        values,
    )
    conn.commit()
    updated = cur.rowcount > 0
    conn.close()
    return updated


if __name__ == "__main__":
    create_goals_table()
    print("Goals table ready.")
