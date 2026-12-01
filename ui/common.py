"""Shared UI plumbing: cached resources, session state and the employee profile.

Every page imports from here, so the vector store, ticket store, analytics
log and agent are created once and shared by all pages and users.
"""

from __future__ import annotations

import uuid

import streamlit as st

from trustdesk.agent import TrustDeskAgent
from trustdesk.analytics import AnalyticsStore
from trustdesk.config import PROJECT_ROOT, Settings
from trustdesk.connectivity import ServiceStatus, check_services
from trustdesk.conversations import ConversationStore, make_user_key
from trustdesk.memory import AnswerMemory
from trustdesk.escalation import UserProfile
from trustdesk.factory import ConfigurationError, build_store
from trustdesk.tickets import TicketStore

__all__ = ["ConfigurationError", "UPLOAD_DIR"]

UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"
ASSETS = PROJECT_ROOT / "assets"


# ---------------------------------------------------------------- settings


def base_settings() -> Settings:
    """Settings from `.env` (set once per run by app.py)."""
    if "_base_settings" not in st.session_state:
        st.session_state["_base_settings"] = Settings.from_env()
    return st.session_state["_base_settings"]


def run_settings() -> Settings:
    """Settings including the sidebar's retrieval overrides."""
    return st.session_state.get("_run_settings") or base_settings()


# ---------------------------------------------------------------- resources


@st.cache_resource(show_spinner=False)
def get_store(base: Settings):
    """One shared vector store per environment config (sliders do not create new stores)."""
    return build_store(base)


@st.cache_resource(show_spinner=False)
def get_tickets(db_path: str) -> TicketStore:
    return TicketStore(db_path)


@st.cache_resource(show_spinner=False)
def get_analytics(db_path: str) -> AnalyticsStore:
    return AnalyticsStore(db_path)


@st.cache_resource(show_spinner=False)
def get_memory(db_path: str, min_similarity: float, ttl_days: int) -> AnswerMemory:
    return AnswerMemory(db_path, min_similarity, ttl_days)


@st.cache_resource(show_spinner=False)
def get_conversations(db_path: str) -> ConversationStore:
    return ConversationStore(db_path, get_tickets(db_path))


@st.cache_resource(show_spinner=False)
def _build_agent(settings: Settings, base: Settings) -> TrustDeskAgent:
    db = str(base.db_path)
    return TrustDeskAgent.from_settings(
        settings, store=get_store(base), tickets=get_tickets(db), analytics=get_analytics(db), memory=memory()
    )


def tickets() -> TicketStore:
    return get_tickets(str(base_settings().db_path))


def memory() -> AnswerMemory:
    b = base_settings()
    return get_memory(str(b.db_path), b.memory_min_similarity, b.memory_ttl_days)


def conversations() -> ConversationStore:
    return get_conversations(str(base_settings().db_path))


def analytics() -> AnalyticsStore:
    return get_analytics(str(base_settings().db_path))


def agent_available() -> bool:
    return base_settings().has_llm or "agent_override" in st.session_state


def get_agent() -> TrustDeskAgent:
    # `agent_override` lets tests and demos inject an agent (e.g. one using a fake LLM).
    override = st.session_state.get("agent_override")
    if override is not None:
        return override
    return _build_agent(run_settings(), base_settings())


@st.cache_data(ttl=300, show_spinner="Checking connections to Anthropic / Pinecone / Tavily…")
def _check(names: tuple[str, ...]) -> list[ServiceStatus]:
    return check_services(list(names))


def service_status() -> list[ServiceStatus]:
    """Reachability of the external services this config uses (cached 5 min).

    Skipped for injected agents (tests/demos) and for services that are not configured.
    """
    base = base_settings()
    if "agent_override" in st.session_state or base.demo_mode:
        return []
    names = []
    if base.has_llm:
        names.append("Anthropic (LLM)")
    if base.uses_pinecone and base.pinecone_api_key:
        names.append("Pinecone (vector DB)")
    if base.web_search_available:
        names.append("Tavily (web search)")
    return _check(tuple(names)) if names else []


service_status.clear = _check.clear  # lets pages force a re-check


def kb_count(store) -> int | str:
    try:
        return store.count()
    except Exception as exc:  # e.g. Pinecone unreachable
        return f"unavailable ({exc.__class__.__name__})"


def business_units() -> list[str]:
    """'global' plus every business-unit sub-folder of the knowledge base."""
    units = {"global"}
    for root in (base_settings().knowledge_base_dir, UPLOAD_DIR):
        if root.exists():
            units.update(p.name.lower() for p in root.iterdir() if p.is_dir())
    return ["global", *sorted(units - {"global"})]


# ---------------------------------------------------------------- session


def init_session() -> None:
    ss = st.session_state
    ss.setdefault("session_id", uuid.uuid4().hex[:12])
    ss.setdefault("messages", [])          # chat: {"role": "user", "content"} / {"role": "assistant", "result", "follow_ups"}
    ss.setdefault("unanswered", [])        # questions in this chat that ended unanswered
    ss.setdefault("open_ticket_id", None)  # ticket raised for this chat
    ss.setdefault("profile_name", "")
    ss.setdefault("profile_email", "")
    ss.setdefault("profile_unit", "global")


def reset_chat() -> None:
    ss = st.session_state
    ss.messages = []
    ss.unanswered = []
    ss.open_ticket_id = None
    ss.session_id = uuid.uuid4().hex[:12]


def current_user() -> UserProfile:
    ss = st.session_state
    return UserProfile.from_dict(
        {"name": ss.get("profile_name"), "email": ss.get("profile_email"), "business_unit": ss.get("profile_unit")}
    )


# ---------------------------------------------------------------- saved chats


def user_key() -> str | None:
    """Key under which the current employee's chats are saved (None = anonymous, not saved)."""
    ss = st.session_state
    return make_user_key(ss.get("profile_name", ""), ss.get("profile_email", ""))


def save_chat() -> None:
    key = user_key()
    ss = st.session_state
    if key and ss.get("messages"):
        try:
            conversations().save(ss.session_id, key, ss.messages, ss.unanswered, ss.open_ticket_id)
        except PermissionError:
            ss.session_id = uuid.uuid4().hex[:12]  # profile changed to another user: save as a new chat
            conversations().save(ss.session_id, key, ss.messages, ss.unanswered, ss.open_ticket_id)


def open_chat(conv_id: str) -> None:
    """Button callback: load a saved chat (follow-up questions continue from its history)."""
    key = user_key()
    conv = conversations().get(conv_id, key) if key else None
    if conv is None:
        flash("That chat no longer exists.", "⚠️")
        return
    ss = st.session_state
    ss.session_id = conv.id
    ss.messages = conv.messages
    ss.unanswered = conv.unanswered
    ss.open_ticket_id = conv.open_ticket_id


def delete_chat(conv_id: str) -> None:
    key = user_key()
    if key and conversations().delete(conv_id, key):
        if st.session_state.get("session_id") == conv_id:
            reset_chat()
        flash("Chat deleted.", "🗑️")


def delete_all_chats() -> None:
    key = user_key()
    if key:
        n = conversations().delete_all(key)
        reset_chat()
        flash(f"Deleted {n} chat(s).", "🗑️")


def chat_history() -> list[dict]:
    """Chat turns in the shape the agent expects for follow-up questions."""
    history = []
    for m in st.session_state.get("messages", []):
        if m["role"] == "user":
            history.append({"role": "user", "content": m["content"]})
        else:
            history.append({"role": "assistant", "content": m["result"].answer})
    return history


def my_tickets() -> list:
    """Tickets of the current employee (by e-mail), or of this chat when no e-mail is set."""
    user = current_user()
    store = tickets()
    if user.email:
        return store.list(user_email=user.email)
    return [t for t in store.list() if t.session_id == st.session_state.get("session_id")]


def flash(message: str, icon: str = "✅") -> None:
    """Show a toast on the next run (survives st.rerun)."""
    st.session_state["_flash"] = (message, icon)


def show_flash() -> None:
    item = st.session_state.pop("_flash", None)
    if item:
        st.toast(item[0], icon=item[1])
