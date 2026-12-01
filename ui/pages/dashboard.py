"""📊 Dashboard - how TrustDesk is doing.

Headline KPIs, question volume, where answers came from, ticket workload and
knowledge gaps (questions the KB could not answer -> articles to write next).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import altair as alt
import pandas as pd
import streamlit as st

from trustdesk.tickets import STATUSES
from ui import common, theme

common.init_session()

SOURCE_NAMES = {"kb": "Company KB", "memory": "Answer memory", "web": "Public web", "direct": "Direct reply", "fallback": "Unanswered"}


def series_color() -> str:
    """Single-series blue, stepped for the active theme."""
    try:
        dark = st.context.theme.type == "dark"
    except Exception:
        dark = False
    return "#3987e5" if dark else "#2a78d6"


def hbar(df: pd.DataFrame, label: str, value: str, title: str, value_title: str) -> alt.Chart:
    """Horizontal bar chart: one series, value labels at the bar ends, tooltip on hover."""
    base = alt.Chart(df).encode(
        y=alt.Y(f"{label}:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False, labelLimit=220)),
        x=alt.X(f"{value}:Q", title=value_title, axis=alt.Axis(tickMinStep=1, grid=True)),
        tooltip=[alt.Tooltip(f"{label}:N", title=title), alt.Tooltip(f"{value}:Q", title=value_title)],
    )
    bars = base.mark_bar(color=series_color(), cornerRadiusEnd=4, size=18)
    labels = base.mark_text(align="left", dx=4).encode(text=f"{value}:Q")
    return (bars + labels).properties(height=max(140, 46 * len(df)))


def pct(x) -> str:
    return "—" if x is None else f"{x:.0%}"


theme.page_header("📊 Dashboard", "Usage, answer quality, human hand-offs and knowledge gaps at a glance.")

period = st.segmented_control(
    "Period", ["Last 24 hours", "Last 7 days", "Last 30 days", "All time"], default="Last 7 days", key="dash_period"
) or "All time"
days = {"Last 24 hours": 1, "Last 7 days": 7, "Last 30 days": 30}.get(period)
since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(timespec="seconds") if days else None

an = common.analytics()
summary = an.summary(since=since)
rows = an.interactions(since=since)
tickets = common.tickets().list()
if since:
    period_tickets = [t for t in tickets if t.created_at >= since]
else:
    period_tickets = tickets
open_tickets = sum(t.is_open for t in tickets)

# --- KPI tiles ---------------------------------------------------------------------
k = st.columns(4)
k[0].metric("Questions asked", summary["total"], help="All chat messages answered in this period.")
k[1].metric("Resolved by TrustDesk", pct(summary["resolution_rate"]),
            help="Support questions answered from the KB or the web (greetings excluded).")
k[2].metric("Answered from company KB", pct(summary["kb_rate"]),
            help="Share of support questions answered with company documents.")
k[3].metric("Employee satisfaction", pct(summary["satisfaction"]),
            help=f"👍 {summary['feedback_up']} · 👎 {summary['feedback_down']} ratings")
k = st.columns(4)
k[0].metric("Employees helped", summary["users"])
k[1].metric("Avg. response time", "—" if summary["avg_latency_ms"] is None else f"{summary['avg_latency_ms'] / 1000:.1f} s")
k[2].metric("Tickets raised", len(period_tickets),
            help=f"{sum(t.source == 'auto' for t in period_tickets)} automatically, "
                 f"{sum(t.source == 'manual' for t in period_tickets)} by employees")
k[3].metric("Open tickets (all time)", open_tickets)
k = st.columns(4)
k[0].metric("Answered from memory", pct(summary["memory_rate"]),
            help="Repeated questions answered instantly from remembered top-graded answers (no search).")
k[1].metric("Follow-up questions", summary["follow_ups"])
k[2].metric("Answers remembered", common.memory().count())

if not rows and not tickets:
    st.info("No activity yet. Ask something on the **Chat** page and the dashboard will fill in.")
    st.stop()

df = pd.DataFrame(rows)

# --- charts ----------------------------------------------------------------------
left, right = st.columns(2, gap="large")

with left:
    st.markdown("##### Questions over time")
    if df.empty:
        st.caption("No questions in this period.")
    else:
        ts = pd.to_datetime(df["created_at"], utc=True)
        freq = "h" if days == 1 else "D"
        volume = ts.dt.floor(freq).value_counts().sort_index().rename_axis("time").reset_index(name="questions")
        line = alt.Chart(volume).mark_line(color=series_color(), strokeWidth=2, point=alt.OverlayMarkDef(size=64, filled=True)).encode(
            x=alt.X("time:T", title=None),
            y=alt.Y("questions:Q", title="Questions", axis=alt.Axis(tickMinStep=1)),
            tooltip=[alt.Tooltip("time:T", title="Time", format="%d %b %H:%M" if days == 1 else "%d %b %Y"),
                     alt.Tooltip("questions:Q", title="Questions")],
        ).properties(height=260)
        st.altair_chart(line, width="stretch")
        with st.expander("View data"):
            st.dataframe(volume, hide_index=True, width="stretch")

with right:
    st.markdown("##### Where answers came from")
    src = pd.DataFrame([{"Source": SOURCE_NAMES[s], "Answers": n} for s, n in summary["by_source"].items()])
    st.altair_chart(hbar(src, "Source", "Answers", "Source", "Answers"), width="stretch")
    st.caption("Answer memory → company KB → web fallback → unanswered (handed to humans). Fewer “Unanswered” is better.")
    with st.expander("View data"):
        st.dataframe(src, hide_index=True, width="stretch")

left, right = st.columns(2, gap="large")
with left:
    st.markdown("##### Tickets by status")
    counts = {s: 0 for s in STATUSES}
    for t in period_tickets:
        counts[t.status] += 1
    tdf = pd.DataFrame([{"Status": s, "Tickets": n} for s, n in counts.items()])
    st.altair_chart(hbar(tdf, "Status", "Tickets", "Status", "Tickets"), width="stretch")

with right:
    st.markdown("##### Tickets by category")
    if period_tickets:
        cdf = pd.Series([t.category for t in period_tickets]).value_counts().rename_axis("Category").reset_index(name="Tickets")
        st.altair_chart(hbar(cdf, "Category", "Tickets", "Category", "Tickets"), width="stretch")
    else:
        st.caption("No tickets in this period.")

# --- knowledge gaps ------------------------------------------------------------------
st.markdown("##### 🔍 Knowledge gaps")
st.caption("Questions the company knowledge base could not answer. Writing KB articles for these reduces tickets.")
gaps = an.knowledge_gaps(since=since)
if gaps:
    gdf = pd.DataFrame(gaps)
    gdf["answer_source"] = gdf["answer_source"].map({"fallback": "⚠️ unanswered", "web": "🌐 web only"})
    gdf["last_asked"] = pd.to_datetime(gdf["last_asked"], utc=True).dt.tz_convert(None).dt.strftime("%d %b %Y %H:%M")
    st.dataframe(
        gdf.rename(columns={"question": "Question", "answer_source": "Outcome", "times": "Times asked", "last_asked": "Last asked"}),
        hide_index=True, width="stretch",
    )
else:
    st.success("No gaps in this period — every support question was answered from the company KB.")

# --- recent activity ------------------------------------------------------------------
st.markdown("##### Recent questions")
if not df.empty:
    recent = df.head(25).copy()
    recent["Time"] = pd.to_datetime(recent["created_at"], utc=True).dt.tz_convert(None).dt.strftime("%d %b %H:%M")
    recent["Answer from"] = recent["answer_source"].map(SOURCE_NAMES)
    recent["Feedback"] = recent["feedback"].map({1: "👍", -1: "👎"}).fillna("")
    recent["Follow-up"] = recent["is_follow_up"].map({1: "↪", 0: ""})
    recent["Ticket"] = recent["ticket_id"].map(lambda x: f"TD-{1000 + int(x)}" if pd.notna(x) else "")
    recent["Response (s)"] = (recent["latency_ms"] / 1000).round(1)
    st.dataframe(
        recent[["Time", "user_name", "business_unit", "question", "Follow-up", "Answer from", "rewrites",
                "Response (s)", "Feedback", "Ticket"]].rename(
            columns={"user_name": "Employee", "business_unit": "Unit", "question": "Question", "rewrites": "Rewrites"}
        ),
        hide_index=True, width="stretch",
    )
    st.download_button("⬇️ Download all interactions (CSV)", df.to_csv(index=False), "trustdesk_interactions.csv", "text/csv")
