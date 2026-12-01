"""🎫 My tickets - employees follow their hand-offs to human IT engineers."""

from __future__ import annotations

import streamlit as st

from ui import common, components, theme

common.init_session()
common.show_flash()

theme.page_header("🎫 My tickets")
user = common.current_user()
if user.email:
    st.caption(f"Tickets raised for **{user.email}** — automatically by TrustDesk or by you via “Talk to a human”.")
else:
    st.caption("Showing tickets from this chat only. Add your e-mail under **👤 Your profile** in the sidebar to see all of yours.")

tickets = common.my_tickets()
if not tickets:
    st.info("You have no tickets. 🎉  If TrustDesk can't answer you, it will raise one here for a human engineer.")
    st.stop()

open_count = sum(t.is_open for t in tickets)
c1, c2, c3 = st.columns(3)
c1.metric("Open", open_count)
c2.metric("Resolved / closed", len(tickets) - open_count)
c3.metric("Waiting on you", sum(t.status == "Waiting on user" for t in tickets))

show = st.segmented_control("Show", ["Open", "All"], default="Open", key="my_tickets_filter")
if show == "Open":
    tickets = [t for t in tickets if t.is_open] or tickets

for t in tickets:
    with st.expander(components.ticket_header(t), expanded=t.status == "Waiting on user"):
        info = st.columns(4)
        info[0].markdown(f"**Status**<br>{theme.status_pill(t.status)}", unsafe_allow_html=True)
        info[1].markdown(f"**Priority**<br>{theme.priority_pill(t.priority)}", unsafe_allow_html=True)
        info[2].markdown(f"**Assigned to**  \n{t.assignee or '— (in queue)'}")
        info[3].markdown(f"**Raised**  \n{components.nice_time(t.created_at)}")
        if t.status == "Waiting on user":
            st.warning("The engineer is waiting for your reply.")
        if t.resolution:
            st.success(f"**Resolution:** {t.resolution}")

        st.markdown("**Your questions**")
        for q in t.questions:
            st.markdown(f"- {q}")

        st.markdown("**Conversation with IT support**")
        components.render_ticket_thread(t)

        if t.is_open:
            with st.form(f"reply-{t.id}", clear_on_submit=True):
                reply = st.text_area("Reply to the engineer", key=f"reply-text-{t.id}")
                if st.form_submit_button("Send reply") and reply.strip():
                    common.tickets().add_message(t.id, author=user.name, role="user", text=reply)
                    common.flash(f"Reply sent on {t.key}.")
                    st.rerun()
        elif t.status == "Resolved":
            if st.button("Reopen — still not fixed", key=f"reopen-{t.id}"):
                common.tickets().update(t.id, status="Open", actor=user.name)
                common.flash(f"{t.key} reopened.")
                st.rerun()
