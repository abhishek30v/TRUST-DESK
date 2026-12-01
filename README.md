# TrustDesk 🛡️
**Evidence-graded agentic RAG assistant for enterprise IT support**

TrustDesk answers employee IT questions (VPN, passwords, laptops, software access, compliance) from the **private company knowledge base first**. It **grades the evidence before answering**. When the evidence is weak it searches the web, rewrites the query and retries, or says it doesn't know. It does not guess. Every answer comes with its **sources** and a **decision trace**.

It is a full chat: **follow-up questions** are understood from the conversation, and **suggested questions** are shown under each answer. When questions **keep ending unanswered** even after the full search, TrustDesk **raises a support ticket automatically** and hands the employee to a **human IT engineer** (human in the loop). Engineers work the tickets in an **Agent console**, and a **Dashboard** shows usage, answer quality and knowledge gaps.

Stack: **LangGraph** (workflow) · **Anthropic Claude** LLM (router / graders / rewriter / answers) · **Pinecone** (vector DB + hosted embeddings) · **Tavily** (web search) · **Streamlit** (UI)

---

## 1. How it works

```
                         Employee message
                                |
              (earlier chat?) [Understand follow-up (LLM)]   "what about Finance?" -> full question
                                |
                         [Answer memory]  --same question answered before (graded GOOD)--> reuse answer -> END
                                | not remembered
                         [Router (LLM)]
                         /               \
                      KB                  Direct ---> [Direct answer] ---> END
                       |
          +---> [Retrieve from Pinecone]
          |            |
          |     [Grade KB evidence (LLM)]  --GOOD--> [Answer from KB] ---> END
          |            | WEAK
          |     [Web search (Tavily)]        (skipped if web search is off)
          |            |
          |     [Grade web evidence (LLM)]  --GOOD--> [Answer from web] -> END
          |            | WEAK
          |     rewrites left?
          |       yes  |  no
          +--[Rewrite query]  +--> [Fallback: "insufficient information"]
                                              |
                                   [Human hand-off]  -> ticket for an IT engineer -> END
```

| Step | What happens | Code |
|---|---|---|
| Router | The LLM decides `kb` (IT/policy question) or `direct` (greeting, small talk) | `route_question` |
| Retrieve | Top-k chunks from Pinecone for the current query | `retrieve_kb` |
| Grade | The LLM marks which passages are relevant and whether they are **sufficient** to answer without guessing. Only relevant passages go forward. | `grade_kb`, `grade_web` |
| Generate | The LLM answers **only** from the graded evidence, citing `[1]`, `[2]`… Web answers are labelled as "not company policy". | `generate_kb_answer`, `generate_web_answer` |
| Web search | Tavily is used only when private evidence is weak | `web_search` |
| Rewrite | The LLM turns vague wording into IT terms, then retrieval runs again (up to `MAX_REWRITES` times) | `rewrite_query` |
| Fallback | Honest "I couldn't find verified information" reply, with a suggestion to raise a ticket | `fallback_answer` |
| Follow-up | Only when there is chat history: the LLM rewrites "what about Finance?" into a self-contained question | `contextualize` |
| Answer memory | Before searching: if the same question (or a close rewording) was answered earlier from the company KB with evidence graded GOOD, that answer is reused with its sources. The KB and the web aren't searched and no LLM call is made. After a good KB answer, it is stored. | `check_memory`, `answer_from_memory` |
| Human hand-off | Counts unanswered questions in the chat and raises a ticket when the limit is reached (see below) | `escalate_to_human` |

### Context and memory

- **Conversation context (follow-ups):** each chat keeps its history. The last `HISTORY_TURNS` turns are used to rewrite a follow-up ("what about Finance?", "and on a Mac?") into a complete question before anything else happens. This also works in a saved chat you reopen.
- **Answer memory:** questions are compared by their key words, ignoring stop-words, case, punctuation and plurals. An identical word set always matches; otherwise the overlap must be at least `MEMORY_MIN_SIMILARITY` (0.8).

  | Answers that are | |
  |---|---|
  | Remembered | Only company-KB answers whose evidence was graded GOOD |
  | Never remembered | Web answers, direct replies and fallbacks |
  | Removed | When an employee gives 👎, when they expire after `MEMORY_TTL_DAYS`, or when the index is cleared |

  Admins can see the remembered answers, how often each was reused, and forget one or all of them on the **📚 Knowledge base** page. The sidebar has an on/off switch.

### Human in the loop (automatic tickets)

One unanswered question is often just vague wording, so TrustDesk first asks the employee to rephrase. If questions **keep** going unanswered after the full search (KB → web → rewrite → retry), it stops and creates a ticket:

| Situation in the current chat | What happens |
|---|---|
| Unanswered questions < `ESCALATE_AFTER_FALLBACKS` (default 2) | "Try rephrasing… I'll raise a ticket after *N* more", plus a **🙋 Talk to a human** button |
| Limit reached | **Ticket TD-1001 raised automatically**, with the employee, all unanswered questions, a category and priority guess, and the full decision trace (so the engineer sees what was already searched) |
| A ticket is already open for the chat | Further unanswered questions are **added to that ticket**, so there are no duplicates |
| The employee clicks **🙋 Talk to a human** | A ticket is raised right away, with their note |

The engineer picks the ticket up in the **Agent console**: they assign it, message the employee, set the status (Open → In progress → Waiting on user → Resolved → Closed) and write a resolution. They can also tick **Publish resolution to the knowledge base**, which turns the question and resolution into a KB article. The next employee then gets an instant, cited answer. Employees follow their tickets and reply under **My tickets**.

Priority is guessed from keywords: security or data-exposure words give High or Critical. The code is in `trustdesk/escalation.py`.

Every node adds a line to the **decision trace**, for example:

```
1. Router            - Route -> KB. Question about account lockout policy.
2. Retrieve KB       - Query "..." -> 4 chunk(s): Corporate Password Policy (0.83), ...
3. Grade KB evidence - GOOD - 2 relevant chunk(s). Passages state the lockout threshold and duration.
4. Generate answer   - Grounded answer from 2 company KB chunk(s).
```

### Knowledge base ingestion

```
PDF / DOCX / TXT / MD  ->  text splitting (chunks ~800 chars, 120 overlap)
                       ->  embeddings (Pinecone Inference: multilingual-e5-large)
                       ->  Pinecone index (serverless, created automatically)
```

**Multi-unit support:** put unit-specific documents in a sub-folder, for example `knowledge_base/finance/…`. The folder name is stored as the chunk's `unit`. The assistant then tells employees which rule applies to which business unit (for example, Finance needs a YubiKey for VPN while everyone else uses the Authenticator app).

---

## 2. Project structure

```
Trust Desk/
├── app.py                     # Streamlit entry: page navigation + sidebar (profile, status, settings)
├── .streamlit/config.toml     # Theme: light + dark palettes, rounded corners
├── assets/                    # Logo (logo.svg) and collapsed-sidebar icon (icon.svg)
├── ui/
│   ├── common.py              # Shared resources (agent, stores) and session state
│   ├── components.py          # Answer card, sources, decision trace, ticket thread
│   ├── theme.py               # Look & feel: stylesheet, colour pills, hero / page headers
│   └── pages/
│       ├── chat.py            # 💬 Chat: follow-ups, suggestions, feedback, live progress, talk to a human
│       ├── my_tickets.py      # 🎫 Employee view of their tickets (status, replies, resolution)
│       ├── agent_console.py   # 🧑‍💻 IT engineers: queue, assign, reply, resolve, publish to KB
│       ├── dashboard.py       # 📊 KPIs, charts, knowledge gaps, recent questions
│       └── knowledge_base.py  # 📚 Ingest sample KB, upload documents, clear index
├── scripts/ingest.py          # CLI: load documents into the vector store
├── trustdesk/
│   ├── config.py              # All settings, read from .env
│   ├── schemas.py             # Document + structured LLM outputs (route, grade, rewrite, follow-up, suggestions)
│   ├── prompts.py             # Every prompt in one place
│   ├── llm.py                 # AnthropicLLM (structured outputs + text) and TieredLLM (Opus / Haiku split)
│   ├── web_search.py          # Tavily adapter (+ disabled stub)
│   ├── factory.py             # Builds LLM / vector store / web search from settings
│   ├── agent.py               # TrustDeskAgent.ask(question, history=...) -> AgentResult  (main entry point)
│   ├── escalation.py          # Human-in-the-loop policy: when to raise a ticket, category/priority
│   ├── tickets.py             # Ticket store (SQLite): create, assign, message, resolve
│   ├── analytics.py           # Interaction log (SQLite) + dashboard metrics + knowledge gaps
│   ├── memory.py              # Answer memory: reuse top-graded answers for repeated questions
│   ├── conversations.py       # Saved chats per user (save / reopen / delete)
│   ├── db.py                  # Small SQLite helper
│   ├── demo_llm.py            # Offline rule-based stand-in for the LLM (demo mode)
│   ├── connectivity.py        # Plain-language network errors + service reachability check
│   ├── graph/
│   │   ├── state.py           # GraphState: what flows between nodes
│   │   ├── nodes.py           # One method per workflow step + the routing decisions
│   │   └── builder.py         # Wires nodes and edges into a LangGraph StateGraph
│   ├── retrieval/
│   │   ├── embeddings.py      # Pinecone hosted embeddings / local hashing embedder
│   │   └── vector_store.py    # PineconeVectorStore / InMemoryVectorStore
│   └── ingestion/
│       ├── loaders.py         # PDF, DOCX, TXT, MD -> text (+ unit metadata)
│       ├── chunking.py        # Overlapping, boundary-aware text splitter
│       ├── pipeline.py        # load -> chunk -> embed -> upsert
│       └── resolutions.py     # Resolved ticket -> KB article
├── data/knowledge_base/       # Sample KB: IT (global) + finance/ + hr/ + healthcare/
└── tests/                     # pytest suite (no API keys needed) + optional live tests
```

**Design idea:** every external service sits behind a small interface (`LLMClient`, `VectorStore`, `WebSearch`). The workflow in `graph/nodes.py` doesn't know whether it's talking to Claude and Pinecone or to test fakes. That's why every branch of the diagram can be tested offline.

**Where to start reading:** `agent.py` → `graph/builder.py` → `graph/nodes.py` → `prompts.py`.

---

## 3. Setup

Requires Python 3.10+.

```powershell
cd "Trust Desk"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      # then edit .env
```

Fill in `.env`:

| Variable | Required? | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | **yes** (or use demo mode) | Claude for the router, graders, rewriter and answers. Get a key at https://console.anthropic.com |
| `ANTHROPIC_MODEL`, `ANTHROPIC_FAST_MODEL` | | `ANTHROPIC_MODEL` (`claude-opus-5-5`, medium effort) does evidence grading and final answers. `ANTHROPIC_FAST_MODEL` (`claude-haiku-5-5`, low effort) does routing, follow-ups, rewrites, suggestions and greetings, and takes over automatically when the main model is rate-limited or overloaded. Grading and routing use Claude's structured outputs, so replies always match the schema. On Opus, server-side refusal fallbacks are on. Set both to the same name to use one model. |
| `PINECONE_API_KEY` | for `VECTOR_STORE=pinecone` | Vector DB + hosted embeddings |
| `TAVILY_API_KEY` | optional | Web-search fallback. Without it, the web step is skipped |
| `VECTOR_STORE` | | `pinecone` (default) or `memory`, a local JSON-file store for demos without a Pinecone account |
| `TOP_K`, `MAX_REWRITES`, `CHUNK_SIZE`, `CHUNK_OVERLAP` | | Tuning |
| `ESCALATE_AFTER_FALLBACKS` | | Unanswered questions in one chat before a ticket is raised automatically (default `2`; `1` = ticket on the first one) |
| `HISTORY_TURNS` | | Earlier chat turns used to understand follow-up questions (default `6`) |
| `DB_PATH` | | SQLite file for tickets, analytics, answer memory and saved chats (default `data/trustdesk.db`) |
| `ANSWER_MEMORY`, `MEMORY_MIN_SIMILARITY`, `MEMORY_TTL_DAYS` | | Answer memory on/off (default on), match strictness (0.8), expiry in days (30) |

> **Behind a corporate proxy (for example Zscaler)?** TrustDesk uses `truststore`, so Python trusts the same certificates as Windows. If the proxy *blocks* `api.anthropic.com` or `*.pinecone.io` (you'll get a 403 "Internet Security by Zscaler" page), ask IT to allow these domains.

> **Local demo without Pinecone:** set `VECTOR_STORE=memory`. It uses a simple keyword-hashing embedder: fine for trying the flow, but use Pinecone for real semantic search.

---

## 4. Run

### Quick demo: no API keys, no internet

```powershell
streamlit run app.py
```

If `ANTHROPIC_API_KEY` is empty, TrustDesk starts in **🧪 Demo mode**. You can also switch it on in the sidebar, or set `DEMO_MODE=true` in `.env`. Use it when you have no key yet, or Anthropic or Pinecone is blocked, for example by a corporate proxy:

- **The real workflow runs.** The LangGraph steps are unchanged: follow-up → router → retrieve → grade → rewrite → retry → fallback → automatic ticket. The decision trace shows every step.
- **No LLM.** A transparent rule-based stand-in (`trustdesk/demo_llm.py`) replaces it:

  | Step | Demo rule |
  |---|---|
  | Router | Keyword routing |
  | Grader | Evidence is graded by key-term coverage; synonyms count, so "tunnel" counts as "vpn" |
  | Rewriter | Adds IT synonyms to vague words |
  | Answers | Extracts the relevant sections, with `[n]` citations |
  | Suggested questions | Built from the documents' headings |

- **No Pinecone.** The sample documents are indexed locally and automatically (`data/demo_index.json`).
- **Sample documents:** in `data/knowledge_base/`:

  | Area | Covers |
  |---|---|
  | IT | passwords, VPN, laptops, software, email/Teams |
  | `finance/` | Finance unit rules |
  | `hr/` | HR systems, onboarding, leavers |
  | `healthcare/` | Healthcare unit compliance |

- **Starter questions** on the Chat page cover every area. The **🙋 Beyond the KB** group shows the fallback and the automatic ticket. Tickets, the Agent console, the Dashboard and the Knowledge base page all work in demo mode.

Demo answers are extracts from the documents, not AI-written text. Turn demo mode off to use Claude and Pinecone.

### Full setup (Claude + Pinecone)

```powershell
# 1. Load the knowledge base (sample docs, or --path your_folder)
python -m scripts.ingest --reset

# 2. Start the UI
streamlit run app.py
```

The UI has five pages:

| Page | For | What you can do |
|---|---|---|
| 💬 **Chat** | Employees | Click a starter question (grouped by topic) or type your own. **Ask follow-ups** ("and on a Mac?"). Click **suggested next questions** under an answer. Watch the agent's steps live. Each answer shows where it came from (✅ Company KB · 🌐 Web · 💬 Direct · ⚠️ Insufficient), plus **Sources** and the **Decision trace**. Rate answers 👍/👎, use **🙋 Talk to a human**, start a new chat, or download the transcript. Repeated questions are answered instantly from 🧠 **memory**. **Your chats** in the sidebar are saved under your e-mail or name: reopen one and keep asking follow-ups, delete one 🗑️, or delete all. |
| 🎫 **My tickets** | Employees | See tickets raised for you, their status, who is working on them, and the resolution. Reply to the engineer, or reopen a ticket if it's not fixed. |
| 🧑‍💻 **Agent console** | IT engineers | Queue counts by status. Filter the queue (status, priority, category, only mine). See the employee's unanswered questions and what TrustDesk already tried. Assign to yourself, message the employee, change status and priority, resolve, and **publish the resolution to the KB**. |
| 📊 **Dashboard** | IT leads | KPIs: questions, resolution rate, % answered from KB, satisfaction, response time, tickets. Charts: questions over time, where answers came from, tickets by status and category. Also **knowledge gaps** (questions the KB couldn't answer), recent questions, and a CSV export. |
| 📚 **Knowledge base** | IT admins | List documents, ingest the sample KB, upload PDF/DOCX/TXT/MD for a business unit, review or forget remembered answers, clear the index. |

The sidebar holds **👤 Your profile** (name, e-mail and business unit, used on tickets and analytics), system status, and the retrieval settings (top-k, max rewrites, web fallback).

Use it from Python:

```python
from trustdesk.config import Settings
from trustdesk.agent import TrustDeskAgent

agent = TrustDeskAgent.from_settings(Settings.from_env())
r = agent.ask("How do I connect to the VPN?")
print(r.answer_source, r.answer)
for s in r.sources: print(s.citation_label(), s.source)
for t in r.trace:   print(t["step"], "-", t["detail"])

r2 = agent.ask("What about Finance?", history=r.as_history())   # follow-up
print(r2.standalone_question)                                    # "...VPN requirements for Finance..."
print(agent.suggest_follow_ups(r2))                              # suggested next questions
```

---

## 5. Tests

```powershell
pytest                       # offline suite: no keys, no network
pytest tests/test_live.py -v # real LLM calls; runs only if ANTHROPIC_API_KEY is set
```

The offline suite uses a rule-based `FakeLLM` and `FakeWebSearch` (`tests/fakes.py`) against the **real** sample knowledge base and the **real** LangGraph workflow. It covers:

| Scenario | Expected path |
|---|---|
| Greeting ("Hi there") | Router → Direct (no retrieval, no grading) |
| Password reset question | Router → Retrieve → Grade **GOOD** → KB answer; web never called |
| Finance-specific question | KB answer citing the `finance` unit document |
| Question the KB can't answer (Windows dark mode) | KB **WEAK** → Web → Grade **GOOD** → web answer |
| Vague wording ("the tunnel thingy keeps rejecting me") | KB weak → web weak → **Rewrite** → Retrieve again → KB answer |
| Nothing anywhere | Retries exactly `MAX_REWRITES` times → **Fallback** (no guessing) |
| `MAX_REWRITES=0`, web disabled, Tavily down, empty KB | No rewrite / web skipped / no crash / no needless LLM grading call |
| Grader says "sufficient" but marks nothing relevant | Treated as weak |
| Follow-up "What about Finance?" after a VPN question | **Understand follow-up** → resolved to the Finance VPN question → KB answer from the `finance` doc |
| 1st unanswered question in a chat | Fallback → hand-off says "waiting" (1 more before a ticket); no ticket yet |
| 2nd unanswered question in the same chat | **Ticket TD-1001 raised automatically** with both questions, the user and the trace |
| More failures while a ticket is open | Added to the same ticket (no duplicates); a resolved ticket is not reused |
| Ticket database broken | Chat still answers; the trace says the ticket could not be raised |

It also covers:
- ingestion: chunking, the PDF/DOCX/MD loaders and unit tagging
- retrieval: in-memory search quality and persistence, and the Pinecone adapter (fake client)
- adapters: the Claude wrapper (structured outputs, effort, refusal handling, rate-limit fallback, Opus/Haiku routing), the Tavily adapter, and settings
- tickets: the lifecycle (assign → message → waiting → user reply → resolve), issue category and priority, and manual tickets
- analytics: logging, feedback, KPIs and knowledge gaps
- UI tests with Streamlit `AppTest`, which drive the real pages with a fake LLM: starter and follow-up chips, follow-up chat, automatic ticket → My tickets → Agent console, dashboard metrics, and an engineer resolving a ticket and publishing it to the KB

The live tests check, against the real LLM, that a KB question is answered with the right facts (5 attempts / 30 minutes), that a greeting is routed directly, and that an off-topic policy question ends in **fallback** rather than a made-up answer.

---

## 6. Extending

- **Different Claude model:** change `ANTHROPIC_MODEL` / `ANTHROPIC_FAST_MODEL` in `.env`. To use another LLM provider, write a class with `structured()` and `generate()` in `llm.py` and return it from `factory.build_llm`.
- **Tune behaviour:** all prompts are in `prompts.py`.
- **New step in the workflow:** add a method to `TrustDeskNodes`, register it in `graph/builder.py`, and add a test in `tests/test_workflow.py`.
- **New document type:** add a reader to `_READERS` in `ingestion/loaders.py`.
- **Real ticketing system (ServiceNow, Jira…):** keep `Escalator` and replace `TicketStore.create` with a call to your tool's API.
- **New UI page:** add a file to `ui/pages/` and register it in `app.py`.
