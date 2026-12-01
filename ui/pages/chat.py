"""💬 Chat - the employee-facing assistant.

* multi-turn: follow-up questions are understood using the chat history
* suggested starter questions and follow-up chips after each answer
* live progress of the agent's steps while it works
* 👍/👎 feedback on every answer (feeds the dashboard)
* human hand-off: automatic ticket after repeated unanswered questions,
  or "Talk to a human" at any time
"""

from __future__ import annotations

import streamlit as st

from trustdesk.connectivity import friendly_error
from ui import common, components, theme

STARTERS = {
    "🔐 Accounts & passwords": [
        "How do I reset my password?",
        "How many failed sign-ins lock my account?",
    ],
    "🌐 VPN & network": [
        "My VPN says authentication failed, what should I do?",
        "the tunnel thingy keeps rejecting me",
    ],
    "💻 Laptops & devices": [
        "My laptop is very slow, what can I do?",
        "My laptop is asking for a BitLocker recovery key",
    ],
    "📧 Email, Teams & software": [
        "My mailbox is full, what should I do?",
        "How do I request software that is not in the catalog?",
    ],
    "🏢 Finance · HR · Healthcare": [
        "What MFA do Finance employees need for VPN?",
        "When are a leaver's accounts disabled?",
        "How quickly must Healthcare staff report a patient data exposure?",
    ],
    "🙋 Beyond the KB (human hand-off)": [
        "Hi! What can you help me with?",
        "How do I enable dark mode in Windows 11?",
        "What is the office parking policy?",
    ],
}

ss = st.session_state
common.init_session()
common.show_flash()


def ask_later(question: str) -> None:
    """Button callback: queue a question for this run."""
    ss["pending_question"] = question


def save_feedback(interaction_id: int) -> None:
    value = ss.get(f"fb_{interaction_id}")
    common.analytics().set_feedback(interaction_id, None if value is None else (1 if value == 1 else -1))
    if value == 0:
        # A 👎 means the answer should not be reused: drop it from answer memory.
        result = next((m["result"] for m in ss.messages
                       if m["role"] == "assistant" and m["result"].interaction_id == interaction_id), None)
        forgotten = False
        if result is not None and result.answer_source in ("kb", "memory"):
            forgotten = common.memory().forget_question(result.standalone_question or result.question)
        common.flash("Sorry about that." + (" I removed this answer from memory." if forgotten else "")
                     + " Use 🙋 Talk to a human if you still need help.", "🙏")


def last_question_and_trace() -> tuple[str, list[dict]]:
    for m in reversed(ss.messages):
        if m["role"] == "assistant":
            return m["result"].question, m["result"].trace
    return "", []


@st.dialog("🙋 Talk to a human")
def talk_to_human() -> None:
    question, trace = last_question_and_trace()
    user = common.current_user()
    open_ticket = common.tickets().get(ss.open_ticket_id) if ss.open_ticket_id else None
    if open_ticket and open_ticket.is_open:
        st.info(f"You already have an open ticket for this chat: **{open_ticket.key}**. Your message will be added to it.")
    if not user.email:
        st.caption("Tip: add your name and e-mail under **👤 Your profile** in the sidebar so the engineer can reach you.")
    issue = st.text_area("What do you need help with?", value=question, height=90)
    note = st.text_area("Anything else the engineer should know?", placeholder="Exact error message, what you already tried, urgency…")
    if st.button("Send to IT support", type="primary", disabled=not issue.strip()):
        if open_ticket and open_ticket.is_open:
            text = issue.strip() + (f"\n\n{note.strip()}" if note.strip() else "")
            common.tickets().add_message(open_ticket.id, author=user.name, role="user", text=text)
            common.flash(f"Added to ticket {open_ticket.key}.", "🎫")
        else:
            agent = common.get_agent()
            t = agent.raise_ticket([issue.strip()], user=user, session_id=ss.session_id, trace=trace, note=note.strip())
            ss.open_ticket_id = t.id
            ss.unanswered = []
            common.flash(f"Ticket {t.key} raised — a human IT engineer will follow up.", "🎫")
        common.save_chat()
        st.rerun()


def handle(question: str) -> None:
    agent = common.get_agent()
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant", avatar="🛡️"):
        status = st.status("Routing, retrieving and grading evidence…", expanded=True)
        try:
            result = agent.ask(
                question,
                history=common.chat_history(),
                user=common.current_user(),
                session_id=ss.session_id,
                unanswered=ss.unanswered,
                open_ticket_id=ss.open_ticket_id,
                on_step=lambda step: status.write(f"**{step['step']}** — {step['detail']}"),
            )
        except Exception as exc:
            status.update(label="Something went wrong", state="error")
            st.error(friendly_error(exc), icon="🚫")
            return
        status.update(label=f"Done in {result.latency_ms / 1000:.1f}s", state="complete", expanded=False)
        with st.spinner("Suggesting follow-up questions…"):
            follow_ups = agent.suggest_follow_ups(result)

    ss.messages.append({"role": "user", "content": question})
    ss.messages.append({"role": "assistant", "result": result, "follow_ups": follow_ups})

    esc = result.escalation
    if esc is not None:
        if esc.action == "waiting":
            ss.unanswered = esc.unanswered
        elif esc.ticket is not None:
            ss.open_ticket_id = esc.ticket.id
            ss.unanswered = []
            if esc.action == "ticket_created":
                common.flash(f"Ticket {esc.ticket.key} raised automatically.", "🎫")
    common.save_chat()
    st.rerun()


def transcript_markdown() -> str:
    lines = ["# TrustDesk conversation", ""]
    for m in ss.messages:
        if m["role"] == "user":
            lines += [f"**You:** {m['content']}", ""]
        else:
            r = m["result"]
            lines += [f"**TrustDesk ({r.answer_source}):** {r.answer}", ""]
            for i, d in enumerate(r.sources, start=1):
                lines.append(f"  [{i}] {d.citation_label()} — {d.source}")
            if r.ticket:
                lines.append(f"  Ticket: {r.ticket.key}")
            lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------- page

_run = common.run_settings()
with st.container(key="hero"):
    st.title("TrustDesk — IT Support Assistant")
    st.caption(
        "Answers come from the private company knowledge base first. Evidence is graded before answering; "
        "if it is weak, TrustDesk tries the web, rewrites the query, and finally hands you over to a human engineer."
    )
    st.markdown(theme.chips([
        "🧪 Demo mode · offline" if _run.demo_mode else f"⚡ Live · Claude {_run.anthropic_model}",
        f"📚 top-{_run.top_k} retrieval",
        "🧠 Answer memory on" if _run.answer_memory_enabled else "🧠 Answer memory off",
        "💬 Follow-ups on",
        f"🎫 Auto-ticket after {_run.escalate_after_fallbacks} unanswered",
    ]), unsafe_allow_html=True)

def enable_demo() -> None:
    ss.demo_mode = True
    common.reset_chat()


if not common.agent_available():
    st.warning("Set ANTHROPIC_API_KEY in your `.env` file to start chatting, or try the offline demo. See README.md.")
    st.button("🧪 Start demo mode (no API keys needed)", on_click=enable_demo, type="primary")
    st.stop()

if common.base_settings().demo_mode and "agent_override" not in ss and not ss.messages:
    st.info(
        "🧪 **Demo mode** — running offline on the sample IT, Finance, HR and Healthcare documents. "
        "The full workflow runs (routing, retrieval, evidence grading, query rewrite, fallback, automatic tickets); "
        "a rule-based stand-in replaces the AI model, so answers are extracts from the documents. "
        "Turn it off in the sidebar to use Claude + Pinecone.",
    )

try:
    common.get_agent()
except common.ConfigurationError as exc:
    st.error(f"Configuration error: {exc}")
    st.stop()

# Catch blocked services up front instead of failing on the first question.
problems = [s for s in common.service_status() if not s.ok]
llm_problem = next((s for s in problems if s.name.endswith("(LLM)")), None)
for s in problems:
    if s is llm_problem:
        continue
    st.warning(f"**{s.name}** is not reachable: {s.detail}. "
               + ("The knowledge base cannot be searched — for a local demo set `VECTOR_STORE=memory` in `.env`."
                  if s.name.startswith("Pinecone") else "Answers will come from the knowledge base only."),
               icon="⚠️")
if llm_problem:
    st.error(
        f"**TrustDesk can't reach its language model (Anthropic Claude): {llm_problem.detail}.**\n\n"
        "Your company network is blocking `api.anthropic.com`, so no question can be answered from this network. "
        "This is a network policy, not a bug. To fix it:\n"
        "1. Ask IT to allow `api.anthropic.com` (and `*.pinecone.io` if you use Pinecone), **or**\n"
        "2. Run TrustDesk on a network without this restriction (e.g. personal laptop / home internet).\n\n"
        "Meanwhile you can show the whole workflow offline with **demo mode**.",
        icon="🚫",
    )
    b1, b2 = st.columns(2)
    b1.button("🧪 Switch to demo mode (offline)", on_click=enable_demo, type="primary", width="stretch")
    if b2.button("🔄 Check connection again", width="stretch"):
        common.service_status.clear()
        st.rerun()
    st.stop()

# Chat actions + saved chats in the sidebar
with st.sidebar:
    theme.section_label("Your chats")
    st.button("New chat", icon=":material/add_comment:", width="stretch", type="primary", disabled=not ss.messages, on_click=common.reset_chat)
    st.download_button(
        "Download transcript", transcript_markdown(), icon=":material/download:", file_name="trustdesk_chat.md", mime="text/markdown",
        width="stretch", disabled=not ss.messages,
    )
    if ss.open_ticket_id:
        t = common.tickets().get(ss.open_ticket_id)
        if t:
            st.caption(f"🎫 Ticket for this chat: **{t.key}** — {t.status}")

    key = common.user_key()
    if not key:
        st.caption("💾 Enter your name or e-mail under **👤 Your profile** to save your chats and reopen them later.")
    else:
        saved = common.conversations().list(key)
        if not saved:
            st.caption("Your chats are saved automatically and will appear here.")
        for conv in saved[:25]:
            current = conv.id == ss.session_id
            col_open, col_del = st.columns([5, 1], vertical_alignment="center")
            col_open.button(
                ("▶ " if current else "") + conv.title,
                key=f"open-{conv.id}", on_click=common.open_chat, args=(conv.id,), width="stretch",
                type="primary" if current else "secondary",
                help=f"{conv.message_count} question(s) · last used {components.nice_time(conv.updated_at)}",
            )
            col_del.button("", icon=":material/delete:", key=f"del-{conv.id}", on_click=common.delete_chat, args=(conv.id,),
                           help="Delete this chat")
        if saved:
            with st.popover("Delete all my chats", icon=":material/delete_sweep:", width="stretch"):
                st.write(f"Permanently delete all **{len(saved)}** saved chat(s) for **{key}**?")
                st.button("Yes, delete all", type="primary", on_click=common.delete_all_chats, key="confirm-delete-all")

# Welcome screen with starter suggestions
if not ss.messages:
    name = common.current_user().name
    greeting = f"Hi {name}! " if name != "Employee" else "Hi! "
    with st.chat_message("assistant", avatar="🛡️"):
        st.markdown(
            f"{greeting}I'm **TrustDesk**. Ask me anything about passwords, VPN, devices, software access or "
            "IT policy. You can ask follow-up questions, and if I can't help, I'll get a human engineer for you."
        )
    st.markdown("#### ✨ Not sure what to ask? Pick a topic")
    groups = list(STARTERS.items())
    for row in range(0, len(groups), 3):
        cols = st.columns(3)
        for offset, (col, (topic, questions)) in enumerate(zip(cols, groups[row:row + 3])):
            n = row + offset
            with col.container(border=True, key=f"topic-{n}"):
                st.markdown(f'<div class="td-topic-title" style="font-weight:700;font-size:1.02rem">{topic}</div>',
                            unsafe_allow_html=True)
                for k, q in enumerate(questions):
                    st.button(q, key=f"starter-{n}-{k}", on_click=ask_later, args=(q,), width="stretch")

# Conversation so far
for i, m in enumerate(ss.messages):
    if m["role"] == "user":
        with st.chat_message("user"):
            st.markdown(m["content"])
        continue
    result = m["result"]
    is_last = i == len(ss.messages) - 1
    with st.chat_message("assistant", avatar="🛡️"):
        components.render_answer(result, key=str(i))
        components.render_escalation(result)

        # action bar: rate the answer / hand over to a human
        with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
            if result.interaction_id is not None:
                st.feedback("thumbs", key=f"fb_{result.interaction_id}", on_change=save_feedback,
                            args=(result.interaction_id,))
            if is_last and st.button("🙋 Talk to a human", key=f"human-{i}"):
                talk_to_human()

        if is_last:
            if m["follow_ups"]:
                st.markdown("**💡 You might also ask**")
                with st.container(horizontal=True, key="chiprow", gap="small"):
                    for j, q in enumerate(m["follow_ups"]):
                        st.button(f"↪ {q}", key=f"fu-{i}-{j}", on_click=ask_later, args=(q,))
            st.caption("💬 Ask a follow-up below — I remember this conversation (e.g. “what about Finance?”, “and on a Mac?”).")

if ss.messages:
    last_topic = next((m["content"] for m in reversed(ss.messages) if m["role"] == "user"), "")
    placeholder = f"Ask a follow-up about “{last_topic[:40]}{'…' if len(last_topic) > 40 else ''}” or a new question…"
else:
    placeholder = "Ask an IT question… (follow-up questions welcome)"
question = st.chat_input(placeholder)
question = question or ss.pop("pending_question", None)
if question:
    handle(question)
