"""TrustDesk - Streamlit user interface.

Run with:  streamlit run app.py

Pages (in ui/pages/):
    Employee  - 💬 Chat, 🎫 My tickets
    IT team   - 🧑‍💻 Agent console (human in the loop), 📊 Dashboard, 📚 Knowledge base

This file only sets up navigation and the shared sidebar (profile, status,
retrieval settings). Shared resources and session state live in ui/common.py.
"""

from __future__ import annotations

import streamlit as st

from trustdesk.config import Settings
from trustdesk.ingestion import ingest_directory
from ui import common, theme

st.set_page_config(page_title="TrustDesk", page_icon="🛡️", layout="wide")
theme.inject_css()

env_settings = Settings.from_env()
# Demo mode (offline, no API keys): default from .env, switchable in the sidebar.
st.session_state.setdefault("demo_mode", env_settings.demo_mode)
base = env_settings.with_overrides(demo_mode=st.session_state.demo_mode)
st.session_state["_base_settings"] = base
common.init_session()

# ---------------------------------------------------------------- navigation

try:
    open_mine = sum(t.is_open for t in common.my_tickets())
    queue = sum(n for s, n in common.tickets().counts_by_status().items() if s in ("Open", "In progress", "Waiting on user"))
except Exception:  # never let a database problem hide the chat
    open_mine = queue = 0

pages = {
    "Employee": [
        st.Page("ui/pages/chat.py", title="Chat", icon=":material/forum:", default=True),
        st.Page("ui/pages/my_tickets.py", title=f"My tickets · {open_mine}" if open_mine else "My tickets",
                icon=":material/confirmation_number:"),
    ],
    "IT team": [
        st.Page("ui/pages/agent_console.py", title=f"Agent console · {queue}" if queue else "Agent console",
                icon=":material/support_agent:"),
        st.Page("ui/pages/dashboard.py", title="Dashboard", icon=":material/monitoring:"),
        st.Page("ui/pages/knowledge_base.py", title="Knowledge base", icon=":material/library_books:"),
    ],
}
st.logo(str(common.ASSETS / "logo.svg"), size="large", icon_image=str(common.ASSETS / "icon.svg"))
page = st.navigation(pages)

# ---------------------------------------------------------------- sidebar


def _llm_status() -> tuple[str, str, str]:
    """(label, detail, state) rows for the status panel."""
    if base.demo_mode:
        return "AI model", "offline demo rules", "demo"
    if not base.anthropic_api_key:
        return "AI model", "ANTHROPIC_API_KEY missing", "bad"
    net = next((s for s in statuses if s.name.endswith("(LLM)")), None)
    if net and not net.ok:
        return "AI model", f"Anthropic {net.state}", "bad"
    return "AI model", f"Claude · {base.anthropic_model}", "ok"


def _store_status() -> tuple[str, str, str]:
    if base.demo_mode:
        return "Knowledge base", "local sample index", "demo"
    if base.uses_pinecone and not base.pinecone_api_key:
        return "Knowledge base", "PINECONE_API_KEY missing", "bad"
    net = next((s for s in statuses if s.name.startswith("Pinecone")), None)
    if net and not net.ok:
        return "Knowledge base", f"Pinecone {net.state}", "bad"
    return "Knowledge base", base.vector_store, "ok"


def _web_status() -> tuple[str, str, str]:
    if base.demo_mode:
        return "Web search", "off in demo mode", "off"
    if not base.tavily_api_key:
        return "Web search", "off (no TAVILY_API_KEY)", "off"
    net = next((s for s in statuses if s.name.startswith("Tavily")), None)
    if net and not net.ok:
        return "Web search", f"Tavily {net.state}", "warn"
    return "Web search", "Tavily", "ok"


with st.sidebar:
    statuses = common.service_status()

    # --- who am I ------------------------------------------------------------
    theme.section_label("Signed in as")
    user = common.current_user()
    st.markdown(theme.profile_card(user.name, user.email, user.business_unit), unsafe_allow_html=True)
    # Decide once per session whether the editor starts open; tying it to the name would
    # collapse the editor as soon as the first field is typed.
    st.session_state.setdefault("_profile_open", user.name == "Employee")
    with st.expander("Edit profile", icon=":material/edit:", expanded=st.session_state._profile_open):
        st.text_input("Name", key="profile_name", placeholder="e.g. Asha Rao")
        st.text_input("E-mail", key="profile_email", placeholder="you@company.com",
                      help="Used on tickets so an IT engineer can contact you, and to save your chats.")
        units = common.business_units()
        if st.session_state.profile_unit not in units:
            st.session_state.profile_unit = "global"
        st.selectbox("Business unit", units, key="profile_unit",
                     help="Unit-specific policies (e.g. Finance, Healthcare) apply to you.")

    # --- system ------------------------------------------------------------------
    theme.section_label("System")
    with st.container(key="sys-card"):
        st.toggle(
            "Demo mode (offline)",
            key="demo_mode",
            on_change=common.reset_chat,
            help="Runs the full workflow on the sample documents with a rule-based stand-in for the LLM. "
                 "No Anthropic / Pinecone / internet needed. Turn off to use the real services from .env.",
        )
        st.markdown(theme.status_panel([_llm_status(), _store_status(), _web_status()]), unsafe_allow_html=True)
        if statuses and st.button("Re-check connections", key="recheck-network", icon=":material/refresh:",
                                  width="stretch"):
            common.service_status.clear()
            st.rerun()

    with st.expander("Retrieval settings", icon=":material/tune:"):
        top_k = st.slider("Chunks to retrieve (top-k)", 1, 10, base.top_k)
        max_rewrites = st.slider("Max query rewrites", 0, 3, base.max_rewrites)
        web_on = st.toggle("Allow web search fallback", value=base.web_search_enabled,
                           disabled=not base.tavily_api_key or base.demo_mode)
        memory_on = st.toggle("Use answer memory", value=base.answer_memory_enabled,
                              help="Reuse top-graded answers when the same question is asked again (skips KB and web search).")
        st.caption(f"Auto-ticket after **{base.escalate_after_fallbacks}** unanswered question(s) in a chat.")
    st.session_state["_run_settings"] = base.with_overrides(
        top_k=top_k, max_rewrites=max_rewrites, web_search_enabled=web_on, answer_memory_enabled=memory_on)

    # Quick start: offer to load the sample KB when the index is empty.
    try:
        store = common.get_store(base)
        count = common.kb_count(store)
    except common.ConfigurationError as exc:
        st.error(str(exc))
        count = None
    if count == 0:
        st.warning("The knowledge base is empty.")
        if st.button("Ingest sample knowledge base", width="stretch"):
            with st.spinner("Chunking, embedding and indexing…"):
                report = ingest_directory(store, base.knowledge_base_dir, base.chunk_size, base.chunk_overlap)
            st.success(f"Indexed {report.files} files → {report.chunks} chunks")

page.run()
