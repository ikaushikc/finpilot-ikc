"""🎯 Financial Goals — view, add, and update savings goals."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from datetime import date
import streamlit as st

from goals import (
    create_goals_table,
    add_goal,
    get_goals,
    update_goal_progress,
    _VALID_TYPES,
)
from goal_advisor import analyze_goals

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Financial Goals", page_icon="🎯", layout="wide")
st.title("🎯 Financial Goals")

create_goals_table()


# ── Helpers ───────────────────────────────────────────────────────────────────
def _progress_color(pct: float) -> str:
    if pct >= 75:
        return "🟢"
    if pct >= 40:
        return "🟡"
    return "🔴"


def _record_status_badge(status: str) -> str:
    return {
        "active": "🔵 Active",
        "completed": "✅ Completed",
        "paused": "⏸ Paused",
        "cancelled": "❌ Cancelled",
    }.get(status, status)


def _health_badge(health_status: str) -> str:
    return {
        "On Track": "✅ On Track",
        "At Risk": "⚠️ At Risk",
        "Behind Schedule": "🔴 Behind Schedule",
        "Completed": "✅ Completed",
        "Paused": "⏸ Paused",
        "Unknown": "❓ Unknown",
    }.get(health_status, health_status)


# ── Load goals ────────────────────────────────────────────────────────────────
df = get_goals()

# ── Goal Health Overview ───────────────────────────────────────────────────────
if not df.empty:
    st.subheader("Goal Health Overview")
    overview_cols = st.columns(min(len(df), 5))
    for i, (_, row) in enumerate(df.iterrows()):
        col = overview_cols[i % len(overview_cols)]
        badge = _health_badge(row["health_status"])
        with col:
            with st.container(border=True):
                st.markdown(f"**{row['goal_name']}**")
                st.caption(f"{row['progress_pct']:.1f}% complete")
                st.markdown(badge)

    st.divider()

# ── Goal selector + detail panel ──────────────────────────────────────────────
if df.empty:
    st.info("No goals yet. Use the form below to add your first goal.")
else:
    goal_names = df["goal_name"].tolist()

    # Build radio labels that include the health badge
    def _radio_label(row) -> str:
        badge_map = {
            "On Track": "✅",
            "At Risk": "⚠️",
            "Behind Schedule": "🔴",
            "Completed": "✅",
            "Paused": "⏸",
            "Unknown": "❓",
        }
        icon = badge_map.get(row["health_status"], "")
        return f"{icon} {row['goal_name']}"

    radio_labels = [_radio_label(r) for _, r in df.iterrows()]
    label_to_name = dict(zip(radio_labels, goal_names))

    st.subheader("Your Goals")
    selected_label = st.radio(
        "Select a goal",
        options=radio_labels,
        horizontal=True,
        label_visibility="collapsed",
    )

    selected = label_to_name[selected_label]
    row = df[df["goal_name"] == selected].iloc[0]
    pct = row["progress_pct"]
    color = _progress_color(pct)

    # Detail card
    with st.container(border=True):
        left, right = st.columns([2, 1])

        with left:
            health_badge = _health_badge(row["health_status"])
            st.markdown(f"### {color} {row['goal_name']}")
            st.caption(
                f"Type: {row['goal_type']}  ·  {_record_status_badge(row['status'])}  ·  {health_badge}"
            )
            st.progress(min(pct / 100, 1.0))
            st.caption(f"{pct:.1f}% complete")

        with right:
            st.metric("Target", f"${row['target_amount']:,.2f}")
            st.metric(
                "Current",
                f"${row['current_amount']:,.2f}",
                delta=f"${row['target_amount'] - row['current_amount']:,.2f} remaining",
            )
            st.metric("Monthly Contribution", f"${row['monthly_contribution']:,.2f}")
            if row["months_to_goal"]:
                st.metric("Est. Months to Goal", row["months_to_goal"])
            if row["target_date"]:
                st.metric("Target Date", row["target_date"])

    # Quick progress update for selected goal
    with st.expander(f"Update progress — {selected}"):
        with st.form(key=f"update_{row['id']}"):
            new_current = st.number_input(
                "Current Amount ($)",
                min_value=0.0,
                value=float(row["current_amount"]),
                step=100.0,
            )
            new_monthly = st.number_input(
                "Monthly Contribution ($)",
                min_value=0.0,
                value=float(row["monthly_contribution"]),
                step=50.0,
            )
            new_status = st.selectbox(
                "Status",
                ["active", "completed", "paused", "cancelled"],
                index=["active", "completed", "paused", "cancelled"].index(row["status"]),
            )
            if st.form_submit_button("Save Changes"):
                ok = update_goal_progress(
                    int(row["id"]),
                    current_amount=new_current,
                    monthly_contribution=new_monthly,
                    status=new_status,
                )
                if ok:
                    st.success("Goal updated.")
                    st.rerun()
                else:
                    st.error("Update failed — goal not found.")

    st.divider()

    # ── Goals summary table ────────────────────────────────────────────────────
    st.subheader("All Goals")
    display = df[[
        "goal_name", "goal_type", "target_amount",
        "current_amount", "progress_pct", "target_date", "health_status", "status",
    ]].copy()
    display.columns = [
        "Goal Name", "Type", "Target ($)",
        "Current ($)", "Progress %", "Target Date", "Health", "Status",
    ]
    display["Target ($)"]  = display["Target ($)"].map("${:,.2f}".format)
    display["Current ($)"] = display["Current ($)"].map("${:,.2f}".format)
    display["Progress %"]  = display["Progress %"].map("{:.1f}%".format)
    display["Health"] = display["Health"].map(_health_badge)
    display.index = range(1, len(display) + 1)
    st.dataframe(display, use_container_width=True)

    st.divider()

    # ── AI Goal Analysis ──────────────────────────────────────────────────────
    st.subheader("AI Goal Analysis")

    if st.button("🎯 Analyze My Goals", type="secondary"):
        with st.spinner("FinPilot is analyzing your goals…"):
            analysis = analyze_goals(df)
        st.session_state["goal_analysis"] = analysis

    if "goal_analysis" in st.session_state:
        raw = st.session_state["goal_analysis"]

        # Split into per-goal blocks on "---" separator
        blocks = [b.strip() for b in raw.split("---") if b.strip()]

        for block in blocks:
            lines = block.splitlines()
            if not lines:
                continue

            # First non-empty line is the goal name
            goal_name_line = lines[0].strip().strip("[]")
            parsed: dict[str, str] = {}
            for line in lines[1:]:
                if ": " in line:
                    key, _, val = line.partition(": ")
                    parsed[key.strip()] = val.strip()

            status = parsed.get("Status", "")
            reason = parsed.get("Reason", "")
            risk   = parsed.get("Risk", "")
            reco   = parsed.get("Recommendation", "")

            status_icon = {
                "On Track": "✅",
                "At Risk": "⚠️",
                "Behind Schedule": "🔴",
                "Completed": "✅",
            }.get(status, "⚪")

            risk_color = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}.get(risk, "⚪")

            with st.container(border=True):
                st.markdown(f"### {goal_name_line}")
                col_s, col_r = st.columns(2)
                col_s.markdown(f"**Status:** {status_icon} {status}")
                col_r.markdown(f"**Risk:** {risk_color} {risk}")
                st.markdown(f"**Reason:** {reason}")
                st.markdown(f"**Recommendation:** {reco}")

st.divider()

# ── Add Goal form ─────────────────────────────────────────────────────────────
st.subheader("Add Goal")

with st.form("add_goal_form", clear_on_submit=True):
    col1, col2 = st.columns(2)

    with col1:
        goal_name   = st.text_input("Goal Name", placeholder="e.g. Emergency Fund")
        goal_type   = st.selectbox("Goal Type", sorted(_VALID_TYPES))
        target_amt  = st.number_input("Target Amount ($)", min_value=1.0,
                                      value=10000.0, step=500.0)
        current_amt = st.number_input("Current Amount ($)", min_value=0.0,
                                      value=0.0, step=100.0)

    with col2:
        target_date  = st.date_input(
            "Target Date",
            value=date(date.today().year + 1, 12, 31),
            min_value=date.today(),
        )
        monthly_cont = st.number_input("Monthly Contribution ($)", min_value=0.0,
                                       value=500.0, step=50.0)
        status       = st.selectbox("Status", ["active", "paused"])

    submitted = st.form_submit_button("Add Goal", type="primary")

if submitted:
    if not goal_name.strip():
        st.error("Goal Name is required.")
    else:
        try:
            new_id = add_goal(
                goal_name=goal_name.strip(),
                goal_type=goal_type,
                target_amount=target_amt,
                current_amount=current_amt,
                target_date=target_date.isoformat(),
                monthly_contribution=monthly_cont,
                status=status,
            )
            st.success(f"Goal '{goal_name}' added (id {new_id}).")
            st.rerun()
        except ValueError as exc:
            st.error(str(exc))
