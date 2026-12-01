"""DemoLLM - an offline, rule-based stand-in for the Claude LLM.

Used by **demo mode** (DEMO_MODE=true or the sidebar toggle) so TrustDesk can
be shown end to end with *no API keys and no internet*. It implements the same
`LLMClient` interface, so the real LangGraph workflow runs unchanged:

  LLM job            | Demo behaviour (transparent rules, no AI)
  -------------------|------------------------------------------------------------
  Router             | greetings / "what can you do" -> direct, everything else -> KB
  Evidence grader    | a passage is relevant when it covers >= 50% of the question's
                     | key terms (synonyms count, e.g. "tunnel" ~ "vpn")
  Query rewriter     | expands vague words with IT synonyms ("pc" -> "laptop")
  Follow-up resolver | "what about Finance?" is merged with the previous question
  Answer generator   | extracts the most relevant sections of the graded passages, with [n] citations
  Follow-up chips    | built from the headings of the documents in the knowledge base

Answers are therefore *extracts* from the documents, never invented text.
"""

from __future__ import annotations

import re
from pathlib import Path

from pydantic import BaseModel

from trustdesk import prompts
from trustdesk.retrieval.embeddings import tokenize
from trustdesk.schemas import (
    EvidenceGrade,
    FollowUpSuggestions,
    RewrittenQuery,
    RouteDecision,
    StandaloneQuestion,
)

DEMO_NOTE = "_🧪 Demo mode: this answer was assembled directly from the documents (no AI model)._"

# Extra filler words that say nothing about the topic.
_FILLER = set(tokenize(
    "say says said need want get got please help know tell about there any one way someone "
    "keep keeps thing thingy stuff work working also again still just really now today "
    "guys hello hi hey thanks thank could would when where why which who "
    # generic office words: they appear in almost every policy, so they prove nothing
    "policy policies office company corporate rule rules guide guideline process procedure "
    "issue problem question information info details"
))

# Vague word -> IT terms used in the documents (applied after tokenizing both sides).
_SYNONYMS_RAW = {
    "tunnel": "vpn globalprotect", "remote": "vpn", "home": "vpn remote",
    "connect": "setup globalprotect connection", "connecting": "setup globalprotect connection",
    "reject": "authentication failed", "rejecting": "authentication failed", "denied": "authentication failed",
    "login": "password sign account", "logon": "password sign account", "signin": "password sign account",
    "locked": "lockout account", "lock": "lockout account", "forgot": "reset password", "forgotten": "reset password",
    "pc": "laptop", "computer": "laptop", "notebook": "laptop", "machine": "laptop",
    "slow": "slow performance", "freeze": "crash slow", "frozen": "crash slow", "dead": "turn",
    "mail": "outlook email", "inbox": "outlook mailbox", "mailbox": "outlook mailbox",
    "chat": "teams", "meeting": "teams", "call": "teams",
    "install": "software catalog", "app": "software", "application": "software", "program": "software",
    "2fa": "mfa", "otp": "mfa authenticator", "token": "mfa yubikey", "authenticator": "mfa",
    "joiner": "onboarding", "joining": "onboarding", "starter": "onboarding", "hire": "onboarding",
    "leaving": "offboarding leaver", "resign": "offboarding leaver", "quit": "offboarding leaver",
    "payroll": "workday", "salary": "workday personal data",
    "spam": "phishing", "scam": "phishing", "suspicious": "phishing", "hacked": "security incident",
    "drive": "sharepoint onedrive", "files": "sharepoint onedrive", "share": "sharepoint",
    "wifi": "network", "internet": "network vpn", "usb": "usb storage", "stolen": "lost stolen",
}
SYNONYMS = {tokenize(k)[0]: set(tokenize(v)) for k, v in _SYNONYMS_RAW.items() if tokenize(k)}

_GREETING = {"hi", "hello", "hey", "thanks", "thank", "thx", "morning", "afternoon", "evening", "bye", "cheers"}
_ABOUT_ME = re.compile(r"what can you|who are you|what do you do|how can you help|what are you|help me with\?*$", re.I)
_FOLLOW_UP_START = re.compile(
    r"^(and|also|what about|how about|and what about|what if|same for|is that|does that|does it|is it|"
    r"can i also|for|in|on|why)\b", re.I
)
_PRONOUNS = {"it", "that", "this", "they", "them", "those", "these", "there", "one", "same"}


def key_terms(text: str) -> list[str]:
    seen, out = set(), []
    for t in tokenize(text):
        if t not in _FILLER and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def expand(terms: list[str]) -> set[str]:
    out = set(terms)
    for t in terms:
        out |= SYNONYMS.get(t, set())
    return out


def coverage(question_terms: list[str], passage_terms: set[str]) -> tuple[float, list[str]]:
    """Share of question terms found in the passage (a term also matches through its synonyms)."""
    if not question_terms:
        return 0.0, []
    matched = [t for t in question_terms if t in passage_terms or SYNONYMS.get(t, set()) & passage_terms]
    return len(matched) / len(question_terms), matched


def _split_passages(evidence: str) -> list[tuple[str, str]]:
    """'[1] label\\ntext\\n\\n[2] label\\ntext' -> [(header, text), ...]"""
    if evidence.strip() == "(no evidence)":
        return []
    parts = re.split(r"\n\n(?=\[\d+\] )", evidence.strip())
    out = []
    for p in parts:
        header, _, body = p.partition("\n")
        out.append((header.strip(), body.strip()))
    return out


def _clean_block(block: str) -> str:
    lines = []
    for line in block.splitlines():
        s = line.rstrip()
        if s.startswith("# "):
            continue  # document title - already in the source label
        if s.startswith("## "):
            s = f"**{s[3:].strip()}**"
        lines.append(s)
    return "\n".join(lines).strip()


class DemoLLM:
    """Implements `LLMClient` (structured + generate) with simple, explainable rules."""

    def __init__(self, knowledge_dirs: list[str | Path] | None = None):
        self.knowledge_dirs = [Path(d) for d in (knowledge_dirs or [])]
        self._outline: list[dict] | None = None

    # ------------------------------------------------------------ structured
    def structured(self, system: str, prompt: str, schema: type[BaseModel]) -> BaseModel:
        if schema is RouteDecision:
            return self._route(prompt)
        if schema is EvidenceGrade:
            return self._grade(prompt)
        if schema is RewrittenQuery:
            return self._rewrite(prompt)
        if schema is StandaloneQuestion:
            return self._contextualize(prompt)
        if schema is FollowUpSuggestions:
            return self._follow_ups(prompt)
        raise ValueError(f"DemoLLM does not support {schema.__name__}")

    def _route(self, question: str) -> RouteDecision:
        words = re.findall(r"[a-z]+", question.lower())
        if _ABOUT_ME.search(question.strip()):
            return RouteDecision(route="direct", reason="Question about the assistant itself.")
        if words and set(words) & _GREETING and len(key_terms(question)) <= 1:
            return RouteDecision(route="direct", reason="Greeting / small talk.")
        return RouteDecision(route="kb", reason="IT support question - checking the company knowledge base.")

    def _grade(self, prompt: str) -> EvidenceGrade:
        question = prompt.split("Question:\n", 1)[1].split("\n\nEvidence passages:", 1)[0]
        passages = _split_passages(prompt.split("Evidence passages:\n", 1)[1])
        q_terms = key_terms(question)
        q_words = {w.lower() for w in re.findall(r"[A-Za-z]+", question)}
        relevant, unit_only, best, best_matched = [], [], 0.0, []
        for i, (header, text) in enumerate(passages, start=1):
            cov, matched = coverage(q_terms, set(tokenize(header + " " + text)))
            if cov >= 0.5 and len(matched) >= min(2, len(q_terms)):
                unit = re.search(r"\[(\w+)\]\s*$", header)
                # Unit-specific rules only answer questions that mention that unit ...
                if unit and unit.group(1).lower() not in q_words:
                    unit_only.append(i)
                else:
                    relevant.append(i)
            if cov > best:
                best, best_matched = cov, matched
        relevant = relevant or unit_only  # ... unless no general document covers the question
        if relevant:
            reason = (f"Passage(s) {', '.join(map(str, relevant))} cover the key terms "
                      f"({', '.join(best_matched)}) - {best:.0%} of the question.")
        else:
            reason = f"Best passage covers only {best:.0%} of the question's key terms ({', '.join(q_terms) or 'none'})."
        return EvidenceGrade(relevant_ids=relevant, sufficient=bool(relevant), reason=reason)

    def _rewrite(self, prompt: str) -> RewrittenQuery:
        original = prompt.split("Original employee question:\n", 1)[1].split("\n\n", 1)[0]
        terms = key_terms(original)
        extra = sorted(expand(terms) - set(terms))
        query = " ".join(terms + extra) or original
        reason = (f"Added IT terms for vague words: {', '.join(extra)}." if extra
                  else "Kept only the key terms of the question.")
        return RewrittenQuery(query=query, reason=reason)

    def _contextualize(self, prompt: str) -> StandaloneQuestion:
        latest = prompt.split("Latest message:\n", 1)[1].strip()
        convo = prompt.split("Conversation so far:\n", 1)[1].split("\n\nLatest message:", 1)[0]
        previous = [line[len("Employee: "):] for line in convo.splitlines() if line.startswith("Employee: ")]
        if not previous:
            return StandaloneQuestion(question=latest, is_follow_up=False)
        words = re.findall(r"[a-z']+", latest.lower())
        short = len(key_terms(latest)) <= 2
        is_follow_up = bool(_FOLLOW_UP_START.match(latest.strip())) or (short and bool(set(words) & _PRONOUNS))
        if not is_follow_up:
            return StandaloneQuestion(question=latest, is_follow_up=False)
        focus = re.sub(r"^(and|also|what about|how about|and what about|same for)\s+", "", latest.strip(), flags=re.I)
        focus = focus.rstrip("?.! ")
        base = previous[-1].rstrip("?.! ")
        return StandaloneQuestion(question=f"{base} - {focus}?", is_follow_up=True)

    def _follow_ups(self, prompt: str) -> FollowUpSuggestions:
        question = prompt.split("Employee question:\n", 1)[1].split("\n\nAnswer given:", 1)[0]
        answer = prompt.split("Answer given:\n", 1)[1] if "Answer given:\n" in prompt else ""
        q_terms = key_terms(question)
        context = set(q_terms) | set(key_terms(answer[:600]))
        docs = self._load_outline()
        if not docs:
            return FollowUpSuggestions(questions=[])

        def doc_score(d):
            cited = d["title"] in answer  # the answer names the document it was built from
            return (cited, len(set(q_terms) & d["terms"]), len(context & d["terms"]), d["unit"] == "global")

        best = max(docs, key=doc_score)
        suggestions = []
        for heading in best["headings"]:
            h_terms = key_terms(heading)
            if h_terms and coverage(h_terms, set(q_terms))[0] >= 0.5:
                continue  # this section is what was just answered
            suggestions.append(_heading_to_question(heading))
            if len(suggestions) == 2:
                break
        # Show off multi-unit support: a unit-specific document on the same topic.
        topic = set(q_terms) & {t for d in docs if d["unit"] == "global" for t in d["terms"]}
        mentioned = {w.lower() for w in re.findall(r"[A-Za-z]+", question)}
        for d in docs:
            if best["unit"] != "global":
                break
            if d["unit"] != "global" and d["unit"] not in mentioned and len(topic & d["terms"]) >= 1:
                name = d["unit"].upper() if len(d["unit"]) <= 3 else d["unit"].title()
                suggestions.append(f"What about the {name} unit?")
                break
        return FollowUpSuggestions(questions=suggestions[:3])

    def _load_outline(self) -> list[dict]:
        if self._outline is None:
            docs = []
            for root in self.knowledge_dirs:
                if not root.exists():
                    continue
                for path in sorted(root.rglob("*")):
                    if path.suffix.lower() not in (".md", ".txt") or not path.is_file():
                        continue
                    text = path.read_text(encoding="utf-8", errors="ignore")
                    headings = [m.strip() for m in re.findall(r"^##\s+(.+)$", text, re.M)]
                    title = next(iter(re.findall(r"^#\s+(.+)$", text, re.M)), path.stem)
                    rel = path.relative_to(root)
                    docs.append({
                        "title": title,
                        "headings": headings,
                        "unit": rel.parts[0].lower() if len(rel.parts) > 1 else "global",
                        "terms": set(key_terms(title + " " + " ".join(headings))),
                    })
            self._outline = docs
        return self._outline

    # ------------------------------------------------------------ generate
    def generate(self, system: str, prompt: str) -> str:
        if system == prompts.DIRECT_SYSTEM:
            return self._direct(prompt)
        if system == prompts.FALLBACK_SYSTEM:
            return (
                "I couldn't find verified information about this in the company knowledge base, so I won't guess.\n\n"
                "- Try rephrasing with more detail: the system name, the exact error message, or your business unit.\n"
                "- If it still can't be answered, I'll hand your question to a human IT support engineer through a ticket.\n\n"
                + DEMO_NOTE
            )
        if system in (prompts.ANSWER_KB_SYSTEM, prompts.ANSWER_WEB_SYSTEM):
            return self._extractive_answer(prompt, web=system == prompts.ANSWER_WEB_SYSTEM)
        return DEMO_NOTE

    def _direct(self, question: str) -> str:
        if re.search(r"\b(thanks|thank|thx|cheers)\b", question, re.I):
            return "You're welcome! Ask me anytime if something else comes up. 🙂"
        return (
            "Hi! I'm **TrustDesk**, your IT support assistant. I can help with:\n"
            "- 🔐 passwords, account lockouts and MFA\n"
            "- 🌐 VPN and remote access\n"
            "- 💻 laptop problems\n"
            "- 📧 Outlook, Teams, SharePoint and OneDrive\n"
            "- 📦 software and access requests\n"
            "- 🏢 rules for Finance, HR and Healthcare\n\n"
            "I answer from the company knowledge base and show my sources. If I can't help, I'll get a human engineer for you.\n\n"
            + DEMO_NOTE
        )

    def _extractive_answer(self, prompt: str, web: bool) -> str:
        evidence = prompt.split("Evidence:\n", 1)[1].split("\n\nEmployee question:\n", 1)[0]
        question = prompt.split("\n\nEmployee question:\n", 1)[1]
        q_terms = key_terms(question)
        wanted = expand(q_terms)

        picked, seen = [], set()
        for header, text in _split_passages(evidence):
            n = re.match(r"\[(\d+)\]", header).group(1)
            label = re.sub(r"^\[\d+\]\s*", "", header)
            blocks = [b for b in re.split(r"\n\s*\n", text) if b.strip()]
            scored = [(len(wanted & set(tokenize(b))), b) for b in blocks]
            top = max((s for s, _ in scored), default=0)
            for score, block in scored:
                cleaned = _clean_block(block)
                key = re.sub(r"\W+", " ", cleaned.lower()).strip()
                if score == 0 or score < top * 0.5 or not cleaned or key in seen:
                    continue
                seen.add(key)
                picked.append((n, label, cleaned))
        picked = picked[:4]

        if not picked:
            return "The documents I found don't contain a clear answer to this.\n\n" + DEMO_NOTE

        lines = []
        if web:
            lines.append("_General public guidance, not official company policy — company policy takes precedence._\n")
        else:
            lines.append("Here's what the company knowledge base says:\n")
        units = sorted({m.group(1) for _, label, _ in picked for m in [re.search(r"\[(\w+)\]\s*$", label)] if m})
        if units:
            lines.append(
                f"> ℹ️ Some rules below apply only to the **{', '.join(u.title() for u in units)}** business unit "
                "and take precedence over the general policy for those employees.\n"
            )
        current = None
        for n, label, block in picked:
            if label != current:
                lines.append(f"**{label}** [{n}]")
                current = label
            lines.append(block + "\n")
        lines.append(DEMO_NOTE)
        return "\n".join(lines)


_PROPER = {"outlook", "teams", "microsoft", "sharepoint", "onedrive", "vpn", "mfa", "workday", "bitlocker", "windows"}


def _heading_to_question(heading: str) -> str:
    """Section heading -> clickable follow-up, e.g. 'Account lockout' -> 'Tell me about account lockout'."""
    h = heading.strip().rstrip("?")
    if h.lower().startswith(("how ", "what ", "why ", "when ", "who ", "can ")):
        return h + "?"
    first = h.split()[0] if h.split() else h
    keep_case = first.lower() in _PROPER or any(c.isupper() for c in first[1:])
    return f"Tell me about {h if keep_case else h[:1].lower() + h[1:]}"
