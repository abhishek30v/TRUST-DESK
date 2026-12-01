"""Visual layer: one stylesheet + small HTML helpers.

Pages stay plain Streamlit; styling is attached through *keyed containers*
(Streamlit gives a container created with `key="answer-kb-3"` the CSS class
`st-key-answer-kb-3`), so the CSS below can colour answers by their source,
turn follow-up buttons into chips, etc. Colours are tints / saturated pills
that read well on both the light and the dark theme (.streamlit/config.toml).
"""

from __future__ import annotations

import html

import streamlit as st

# Answer-source colours (identity of where an answer came from). Text on these is white.
SOURCE_COLORS = {
    "kb": "#15803d",        # green  - company knowledge base
    "memory": "#7c3aed",    # violet - remembered answer
    "web": "#c2410c",       # orange - public web
    "direct": "#1d4ed8",    # blue   - small talk
    "fallback": "#b91c1c",  # red    - not answered
}
# Ticket status colours (state), always shown with a text label.
STATUS_COLORS = {
    "Open": "#2563eb", "In progress": "#b45309", "Waiting on user": "#7c3aed",
    "Resolved": "#15803d", "Closed": "#64748b",
}
PRIORITY_COLORS = {"Low": "#64748b", "Medium": "#2563eb", "High": "#c2410c", "Critical": "#b91c1c"}
# Topic accent colours for the starter cards (fixed order).
TOPIC_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6"]

_CSS = """
<style>
/* ---------- layout ---------- */
.block-container { padding-top: 2.2rem; padding-bottom: 6rem; max-width: 1180px; }

/* ---------- buttons: bigger, bolder, smooth ---------- */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button, [data-testid="stPopover"] > div > button {
    min-height: 2.85rem; padding: 0.5rem 1.1rem; font-size: 0.98rem; font-weight: 600;
    border-radius: 0.8rem; transition: transform .12s ease, box-shadow .12s ease, border-color .12s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover, .stFormSubmitButton > button:hover {
    transform: translateY(-1px); box-shadow: 0 6px 16px rgba(37, 99, 235, .18);
}
.stButton > button:active { transform: translateY(0); box-shadow: none; }
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primaryFormSubmit"] {
    background: linear-gradient(135deg, #2563eb 0%, #4f46e5 100%); border: 0; color: #fff;
}
.stButton > button[kind="primary"]:hover { box-shadow: 0 8px 22px rgba(79, 70, 229, .35); }

/* ---------- hero header ---------- */
.st-key-hero {
    background: linear-gradient(120deg, #1e3a8a 0%, #2563eb 55%, #4f46e5 100%);
    border-radius: 1.1rem; padding: 1.4rem 1.6rem 1.2rem; margin-bottom: .6rem;
    box-shadow: 0 10px 30px rgba(37, 99, 235, .25);
}
.st-key-hero h1, .st-key-hero p, .st-key-hero span, .st-key-hero [data-testid="stCaptionContainer"] { color: #fff !important; }
.st-key-hero h1 { font-size: 2rem; padding-bottom: .2rem; }
.st-key-hero [data-testid="stCaptionContainer"] { opacity: .9; font-size: .95rem; }
.td-chip-row { display: flex; flex-wrap: wrap; gap: .45rem; margin-top: .5rem; }
.td-chip { display: inline-flex; align-items: center; gap: .3rem; padding: .22rem .7rem; border-radius: 999px;
           font-size: .8rem; font-weight: 600; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.28); color: #fff; }

/* ---------- page headers (non-chat pages) ---------- */
.st-key-page-head { border-left: 5px solid #2563eb; padding: .2rem 0 .2rem 1rem; margin-bottom: .8rem; }
.st-key-page-head h1 { padding-bottom: .1rem; }

/* ---------- pills ---------- */
.td-pill { display: inline-block; padding: .18rem .65rem; border-radius: 999px; font-size: .78rem; font-weight: 700;
           color: #fff; letter-spacing: .01em; white-space: nowrap; }
.td-note { font-size: .82rem; opacity: .75; margin-left: .4rem; }

/* ---------- answer cards: coloured by where the answer came from ---------- */
[class*="st-key-answer-"] { border-radius: .9rem; padding: .9rem 1.1rem .6rem; border: 1px solid rgba(127,127,127,.18); }
[class*="st-key-answer-kb-"]       { border-left: 5px solid #15803d; background: rgba(21,128,61,.06); }
[class*="st-key-answer-memory-"]   { border-left: 5px solid #7c3aed; background: rgba(124,58,237,.07); }
[class*="st-key-answer-web-"]      { border-left: 5px solid #c2410c; background: rgba(194,65,12,.06); }
[class*="st-key-answer-direct-"]   { border-left: 5px solid #1d4ed8; background: rgba(29,78,216,.05); }
[class*="st-key-answer-fallback-"] { border-left: 5px solid #b91c1c; background: rgba(185,28,28,.06); }

/* ---------- starter topic cards ---------- */
[class*="st-key-topic-"] { border-radius: .9rem; padding: .9rem; height: 100%;
                           transition: box-shadow .15s ease, transform .15s ease; }
[class*="st-key-topic-"]:hover { box-shadow: 0 8px 24px rgba(15, 23, 42, .10); transform: translateY(-2px); }
[class*="st-key-starter-"] button { justify-content: flex-start; text-align: left; font-weight: 500;
                                     min-height: 2.6rem; background: transparent; }
[class*="st-key-starter-"] button:hover { border-color: #2563eb; color: #2563eb; }
[class*="st-key-starter-"] button p { text-align: left; }

/* ---------- follow-up chips ---------- */
[class*="st-key-fu-"] button { border-radius: 999px; min-height: 2.4rem; font-weight: 600; font-size: .9rem;
                               border: 1.5px solid rgba(37,99,235,.45); background: rgba(37,99,235,.07); }
[class*="st-key-fu-"] button:hover { background: rgba(37,99,235,.15); border-color: #2563eb; }
[class*="st-key-human-"] button { border: 1.5px solid rgba(194,65,12,.55); background: rgba(194,65,12,.07); }
[class*="st-key-human-"] button:hover { background: rgba(194,65,12,.15); border-color: #c2410c;
                                         box-shadow: 0 6px 16px rgba(194,65,12,.2); }

/* ---------- chat ---------- */
[data-testid="stChatMessage"] { border-radius: 1rem; padding: .6rem .8rem; }
[data-testid="stChatInput"] textarea { font-size: 1rem; min-height: 3rem; }
[data-testid="stChatInput"] { border-radius: 1rem; box-shadow: 0 6px 24px rgba(15, 23, 42, .12); }

/* ---------- metrics as cards ---------- */
[data-testid="stMetric"] { border: 1px solid rgba(127,127,127,.2); border-radius: .9rem; padding: .85rem 1rem;
                           background: rgba(37, 99, 235, .04); }
[data-testid="stMetricValue"] { font-weight: 700; }

/* ---------- expanders, forms, containers ---------- */
[data-testid="stExpander"] details { border-radius: .8rem; }
[data-testid="stForm"] { border-radius: .9rem; }

/* ---------- sidebar: brand + navigation ---------- */
[data-testid="stSidebarHeader"] { padding-top: 1.1rem; padding-bottom: .6rem; }
[data-testid="stSidebarHeader"] img, [data-testid="stLogo"] { height: 2.4rem !important; max-width: 13rem; }
[data-testid="stSidebarNav"] { padding: .2rem .2rem .6rem; }
[data-testid="stNavSectionHeader"], [data-testid="stSidebarNav"] header {
    text-transform: uppercase; letter-spacing: .08em; font-size: .7rem !important; font-weight: 700;
    opacity: .6; margin: .9rem 0 .25rem .55rem;
}
[data-testid="stSidebarNavLink"] {
    border-radius: .7rem; padding: .55rem .75rem; margin: .12rem 0; min-height: 2.6rem;
    transition: background-color .15s ease, transform .15s ease;
}
[data-testid="stSidebarNavLink"] span { font-size: .95rem; font-weight: 500; }
[data-testid="stSidebarNavLink"]:hover { background: rgba(37, 99, 235, .09); transform: translateX(2px); }
[data-testid="stSidebarNavLink"][aria-current="page"] {
    background: linear-gradient(135deg, #2563eb 0%, #4f46e5 100%);
    box-shadow: 0 6px 16px rgba(37, 99, 235, .28);
}
[data-testid="stSidebarNavLink"][aria-current="page"] span,
[data-testid="stSidebarNavLink"][aria-current="page"] [data-testid="stIconMaterial"] { color: #fff !important; font-weight: 700; }
[data-testid="stSidebarNavSeparator"] { margin: .4rem .6rem .8rem; }

/* ---------- sidebar: content ---------- */
[data-testid="stSidebarUserContent"] { padding-top: .2rem; }
[data-testid="stSidebar"] .stButton > button { min-height: 2.5rem; }
.td-section { text-transform: uppercase; letter-spacing: .08em; font-size: .7rem; font-weight: 700;
              opacity: .6; margin: .6rem 0 .1rem .15rem; }
.td-profile { display: flex; align-items: center; gap: .75rem; padding: .7rem .8rem; border-radius: .9rem;
              border: 1px solid rgba(127,127,127,.2); background: rgba(37, 99, 235, .05); }
.td-avatar { flex: 0 0 2.5rem; height: 2.5rem; border-radius: 50%; display: flex; align-items: center;
             justify-content: center; font-weight: 800; color: #fff; letter-spacing: .02em;
             background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%); }
.td-pinfo { min-width: 0; }
.td-pname { font-weight: 700; font-size: .98rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.td-pmeta { font-size: .78rem; opacity: .7; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.st-key-sys-card { border: 1px solid rgba(127,127,127,.2); border-radius: .9rem; padding: .75rem .8rem .6rem; }
.td-status { display: flex; flex-direction: column; gap: .35rem; margin-top: .1rem; }
.td-status-row { display: grid; grid-template-columns: .7rem 1fr; grid-template-rows: auto auto;
                 column-gap: .55rem; align-items: center; font-size: .82rem; line-height: 1.25; }
.td-dot { grid-row: 1 / span 2; width: .6rem; height: .6rem; border-radius: 50%; box-shadow: 0 0 0 3px rgba(127,127,127,.12); }
.td-status-label { font-weight: 600; }
.td-status-detail { grid-column: 2; font-size: .76rem; opacity: .72; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
[class*="st-key-open-"] button { justify-content: flex-start; font-weight: 500; font-size: .9rem; }
[class*="st-key-open-"] button p { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; text-align: left; }
[class*="st-key-del-"] button { min-height: 2.5rem; padding: .2rem .4rem; }
[class*="st-key-del-"] button:hover { border-color: #b91c1c; color: #b91c1c; }
</style>
"""


def inject_css() -> None:
    topic_rules = "".join(
        f".st-key-topic-{i} {{ border-top: 4px solid {c} !important; }}"
        f".st-key-topic-{i} .td-topic-title {{ color: {c}; }}"
        for i, c in enumerate(TOPIC_COLORS)
    )
    st.html(_CSS.replace("</style>", topic_rules + "\n</style>"))


def pill(text: str, color: str) -> str:
    return f'<span class="td-pill" style="background:{color}">{html.escape(text)}</span>'


def source_pill(source: str, label: str) -> str:
    return pill(label, SOURCE_COLORS.get(source, "#64748b"))


def status_pill(status: str) -> str:
    return pill(status, STATUS_COLORS.get(status, "#64748b"))


def priority_pill(priority: str) -> str:
    return pill(priority, PRIORITY_COLORS.get(priority, "#64748b"))


def chips(items: list[str]) -> str:
    inner = "".join(f'<span class="td-chip">{html.escape(i)}</span>' for i in items)
    return f'<div class="td-chip-row">{inner}</div>'


_DOTS = {"ok": "#16a34a", "warn": "#d97706", "bad": "#dc2626", "off": "#94a3b8", "demo": "#7c3aed"}


def section_label(text: str) -> None:
    """Small uppercase heading that groups sidebar content."""
    st.markdown(f'<div class="td-section">{html.escape(text)}</div>', unsafe_allow_html=True)


def profile_card(name: str, email: str, unit: str) -> str:
    known = name and name != "Employee"
    initials = "".join(w[0] for w in name.split()[:2]).upper() if known else "?"
    title = html.escape(name) if known else "Guest"
    meta = " · ".join(x for x in (email, unit.upper() if len(unit) <= 3 else unit.title()) if x)
    sub = html.escape(meta) if known else "Add your name to save chats"
    return (
        '<div class="td-profile">'
        f'<div class="td-avatar">{html.escape(initials)}</div>'
        f'<div class="td-pinfo"><div class="td-pname">{title}</div><div class="td-pmeta">{sub}</div></div>'
        "</div>"
    )


def status_panel(rows: list[tuple[str, str, str]]) -> str:
    """rows: (label, detail, state) with state in ok / warn / bad / off / demo. Always text + colour."""
    items = "".join(
        f'<div class="td-status-row"><span class="td-dot" style="background:{_DOTS.get(state, "#94a3b8")}"></span>'
        f'<span class="td-status-label">{html.escape(label)}</span>'
        f'<span class="td-status-detail">{html.escape(detail)}</span></div>'
        for label, detail, state in rows
    )
    return f'<div class="td-status">{items}</div>'


def page_header(title: str, subtitle: str = "") -> None:
    """Title with an accent bar, used by the non-chat pages."""
    with st.container(key="page-head"):
        st.title(title)
        if subtitle:
            st.caption(subtitle)
