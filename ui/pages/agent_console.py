"""🧑‍💻 Agent console - the human in the loop.

IT engineers pick up tickets TrustDesk could not resolve, see exactly what the
assistant already searched (decision trace), talk to the employee, resolve
the ticket and - optionally - publish the resolution to the knowledge base so
TrustDesk can answer it by itself next time.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from trustdesk.ingestion import publish_resolution
from trustdesk.tickets import PRIORITIES, STATUSES
from ui import common, components, theme

common.init_session()
common.show_flash()

theme.page_header("🧑‍💻 Agent console", "Human-in-the-loop queue: tickets TrustDesk escalated automatically or employees raised themselves.")

store = common.tickets()
me = common.current_user().name
if me == "Employee":
    st.info("Set your name under **👤 Your profile** in the sidebar - it is used when you assign or reply to tickets.")

# --- queue overview -------------------------------------------------------------
counts = store.counts_by_status()
cols = st.columns(len(STATUSES))
for col, status in zip(cols, STATUSES):
    col.metric(f"{components.STATUS_ICONS[status]} {status}", counts[status])

all_tickets = store.list()
if not all_tickets:
    st.info("The queue is empty. Tickets appear here when TrustDesk can't answer an employee.")
    st.stop()

f1, f2, f3, f4 = st.columns([2, 2, 2, 1])
status_filter = f1.multiselect("Status", STATUSES, default=["Open", "In progress", "Waiting on user"])
priority_filter = f2.multiselect("Priority", PRIORITIES, default=[])
categories = sorted({t.category for t in all_tickets})
category_filter = f3.multiselect("Category", categories, default=[])
only_mine = f4.toggle("Only mine", value=False)

tickets = [
    t for t in all_tickets
    if (not status_filter or t.status in status_filter)
    and (not priority_filter or t.priority in priority_filter)
    and (not category_filter or t.category in category_filter)
    and (not only_mine or t.assignee == me)
]
priority_rank = {p: i for i, p in enumerate(reversed(PRIORITIES))}
tickets.sort(key=lambda t: (priority_rank[t.priority], t.id))

if not tickets:
    st.info("No tickets match these filters.")
    st.stop()

table = pd.DataFrame(
    [
        {
            "Ticket": t.key,
            "Priority": f"{components.PRIORITY_ICONS[t.priority]} {t.priority}",
            "Status": f"{components.STATUS_ICONS[t.status]} {t.status}",
            "Subject": t.subject,
            "Category": t.category,
            "Employee": t.user_name,
            "Unit": t.business_unit,
            "Assignee": t.assignee or "—",
            "Source": "🤖 auto" if t.source == "auto" else "🙋 manual",
            "Updated": components.nice_time(t.updated_at),
        }
        for t in tickets
    ]
)
st.dataframe(table, hide_index=True, width="stretch")

# --- ticket detail ----------------------------------------------------------------
by_label = {f"{t.key} · {t.subject[:60]}": t for t in tickets}
label = st.selectbox("Open ticket", list(by_label))
t = by_label[label]

st.divider()
st.subheader(f"{t.key} — {t.subject}")
st.markdown(
    f"{theme.status_pill(t.status)} {theme.priority_pill(t.priority)} {theme.pill(t.category, '#475569')} "
    f"{theme.pill('🤖 auto-raised' if t.source == 'auto' else '🙋 raised by employee', '#0f766e')}",
    unsafe_allow_html=True,
)
left, right = st.columns([3, 2], gap="large")

with left:
    st.markdown(
        f"**Employee:** {t.user_name}" + (f" ({t.user_email})" if t.user_email else "")
        + f" · **Unit:** {t.business_unit} · **Raised:** {components.nice_time(t.created_at)} "
        + f"({'automatically by TrustDesk' if t.source == 'auto' else 'by the employee'})"
    )
    st.markdown("**Unanswered questions**")
    for q in t.questions:
        st.markdown(f"- {q}")
    with st.expander("📝 Ticket description"):
        st.text(t.description)
    with st.expander("🧭 What TrustDesk already tried (decision trace)", expanded=False):
        if t.trace:
            components.render_trace(t.trace)
        else:
            st.caption("No trace recorded.")
    st.markdown("**Conversation**")
    components.render_ticket_thread(t)

with right:
    if t.assignee != me and me != "Employee":
        if st.button("🙋 Assign to me", width="stretch"):
            store.update(t.id, assignee=me, status="In progress" if t.status == "Open" else None, actor=me)
            common.flash(f"{t.key} assigned to you.")
            st.rerun()

    with st.form(f"update-{t.id}"):
        status = st.selectbox("Status", STATUSES, index=STATUSES.index(t.status))
        priority = st.selectbox("Priority", PRIORITIES, index=PRIORITIES.index(t.priority))
        assignee = st.text_input("Assignee", value=t.assignee)
        reply = st.text_area("Message to the employee", placeholder="Ask for details or explain the fix…")
        resolution = st.text_area("Resolution (shown to the employee)", value=t.resolution)
        publish = st.checkbox(
            "📚 Publish resolution to the knowledge base",
            help="Turns the question + resolution into a KB article so TrustDesk answers it next time.",
        )
        units = common.business_units()
        unit = st.selectbox("Publish for business unit", units,
                            index=units.index(t.business_unit) if t.business_unit in units else 0)
        submitted = st.form_submit_button("Save", type="primary", width="stretch")

    if submitted:
        actor = me if me != "Employee" else "IT support"
        if status == "Resolved" and not resolution.strip():
            st.error("Please write a resolution before marking the ticket as resolved.")
            st.stop()
        if reply.strip():
            store.add_message(t.id, author=actor, role="agent", text=reply)
        updated = store.update(t.id, status=status, priority=priority, assignee=assignee.strip(),
                               resolution=resolution.strip(), actor=actor)
        msg = f"{t.key} saved."
        if publish:
            if not updated.resolution:
                st.error("Write a resolution before publishing it to the knowledge base.")
                st.stop()
            base = common.base_settings()
            try:
                report = publish_resolution(common.get_store(base), updated, common.UPLOAD_DIR, unit,
                                            base.chunk_size, base.chunk_overlap)
                msg += f" Published to the knowledge base ({report.chunks} chunk(s))."
            except Exception as exc:
                st.error(f"Saved, but publishing to the knowledge base failed: {exc}")
                st.stop()
        common.flash(msg)
        st.rerun()
