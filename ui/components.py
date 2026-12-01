"""Reusable pieces of UI: answer cards, sources, decision trace, ticket views."""

from __future__ import annotations

import html
from datetime import datetime

import streamlit as st

from trustdesk.agent import AgentResult
from trustdesk.tickets import Ticket
from ui import theme

SOURCE_BADGES = {
    "kb": ("✅ Answered from company knowledge base", "green"),
    "memory": ("🧠 Answered from memory (previously verified answer)", "violet"),
    "web": ("🌐 Answered from public web (not company policy)", "orange"),
    "direct": ("💬 Direct reply (no company data needed)", "blue"),
    "fallback": ("⚠️ Insufficient verified information", "red"),
}

STATUS_ICONS = {"Open": "🟦", "In progress": "🟨", "Waiting on user": "🟪", "Resolved": "🟩", "Closed": "⬜"}
PRIORITY_ICONS = {"Low": "▫️", "Medium": "🔸", "High": "🔶", "Critical": "🔴"}


def nice_time(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).astimezone().strftime("%d %b %Y, %H:%M")
    except ValueError:
        return iso


# ---------------------------------------------------------------- answers


STEP_ICONS = {
    "Understand follow-up": "↪️", "Answer memory": "🧠", "Router": "🧭", "Retrieve KB": "📚",
    "Grade KB evidence": "⚖️", "Web search": "🌐", "Grade web evidence": "⚖️", "Rewrite query": "✏️",
    "Generate answer": "✍️", "Direct answer": "💬", "Fallback": "⚠️", "Human hand-off": "🙋",
}


def render_answer(result: AgentResult, key: str = "") -> None:
    """Answer card, tinted by where the answer came from (see ui/theme.py)."""
    label, _ = SOURCE_BADGES.get(result.answer_source, ("", "gray"))
    with st.container(key=f"answer-{result.answer_source}-{key or id(result)}"):
        meta = [theme.source_pill(result.answer_source, label)]
        if result.is_follow_up:
            meta.append(f'<span class="td-note">↪ follow-up understood as “{html.escape(result.standalone_question)}”</span>')
        if result.remembered:
            meta.append('<span class="td-note">🧠 saved to answer memory — asking this again will be instant</span>')
        st.markdown(" ".join(meta), unsafe_allow_html=True)
        st.markdown(result.answer)

        cols = st.columns(2)
        if result.sources:
            with cols[0].expander(f"📚 Sources ({len(result.sources)})"):
                for i, d in enumerate(result.sources, start=1):
                    if d.origin == "web":
                        st.markdown(f"**[{i}] [{d.title or d.source}]({d.source})**")
                    else:
                        unit = d.metadata.get("unit", "global")
                        st.markdown(f"**[{i}] {d.title}** — `{d.source}` · unit: `{unit}` · score {d.score:.2f}")
                    st.caption(d.text[:400] + ("…" if len(d.text) > 400 else ""))
        with cols[1].expander(f"🧭 Decision trace · {len(result.trace)} steps · {result.latency_ms / 1000:.1f}s"):
            render_trace(result.trace)
            if result.rewrites:
                st.caption(f"Final search query after {result.rewrites} rewrite(s): “{result.final_query}”")


def render_trace(trace: list[dict]) -> None:
    for n, step in enumerate(trace, start=1):
        icon = STEP_ICONS.get(step["step"], "•")
        st.markdown(f"{icon} **{n}. {step['step']}** — {step['detail']}")


def render_escalation(result: AgentResult) -> None:
    """Explain what happens next when TrustDesk could not answer."""
    esc = result.escalation
    if esc is None:
        return
    t = esc.ticket
    if esc.action == "ticket_created":
        st.success(
            f"🎫 **Ticket {t.key} raised automatically for you.** I couldn't answer "
            f"{len(esc.unanswered)} question(s) in this chat even after searching the company knowledge base, "
            f"the web and a rewritten query, so a human IT engineer will take it from here "
            f"({t.category}, {t.priority} priority). Track it under **My tickets**."
        )
    elif esc.action == "ticket_updated":
        st.info(f"🎫 I added this question to your open ticket **{t.key}**, so the engineer sees it too.")
    else:
        st.info(
            "🤔 Try rephrasing with more detail (system name, exact error message, business unit). "
            f"If I can't answer **{esc.remaining} more** question(s) in this chat, I'll raise a ticket for a "
            "human IT engineer automatically — or use **🙋 Talk to a human** now."
        )


# ---------------------------------------------------------------- tickets


def ticket_header(t: Ticket) -> str:
    return (
        f"{STATUS_ICONS.get(t.status, '')} **{t.key}** · {t.subject[:70]} · "
        f"{t.status} · {PRIORITY_ICONS.get(t.priority, '')} {t.priority}"
    )


def render_ticket_thread(t: Ticket) -> None:
    avatars = {"agent": "🧑‍💻", "user": "👤", "system": "🛡️"}
    for m in t.messages:
        with st.chat_message(m["role"] if m["role"] in ("user",) else "assistant", avatar=avatars.get(m["role"], "🛡️")):
            if m["role"] == "system":
                st.caption(f"{m['author']} · {nice_time(m['at'])} — {m['text']}")
            else:
                st.markdown(f"**{m['author']}** · :gray[{nice_time(m['at'])}]")
                st.markdown(m["text"])
