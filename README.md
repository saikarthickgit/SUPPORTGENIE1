# SupportGenie — Agentic RAG Support Platform

A Product Support AI Agent built on **LangGraph** (orchestration) +
**LangChain** (retrieval/tool abstractions) + **Pinecone** (vector store,
with a fully-functional in-memory fallback for local dev/CI). It answers
questions from a knowledge base with citations, and manages a full ticket
lifecycle (create, escalate, resolve, reopen, delete, list) via real
LangChain tools — fronted by a multi-page, enterprise-style support
console (Dashboard, Tickets, New Ticket, Ticket Detail, Ask Support,
Knowledge Base, Export) rather than a single chat box; see "Enterprise
support console (UI)" below.

## Architecture

```
                         ┌─────────────────────┐
   user message  ─────▶  │  route (regex intent) │
                         └──────────┬───────────┘
                                    │ conditional edge
        ┌────────────┬─────────────┼─────────────┬─────────────┐
        ▼            ▼             ▼             ▼             ▼
  answer_question  create_ticket  escalate_ticket  resolve/reopen  list/get
        │            │             │             │             │
        ▼            └─────────────┴─────────────┴─────────────┘
  HybridRetriever              ticket_tools (LangChain @tool)
  (BM25 + Pinecone/            → TicketStore
   in-memory vectors,
   fused via RRF)
        │
        ▼
  chat_model (ChatOllama → ChatAnthropic/ChatOpenAI → extractive fallback)
```

Everything is a compiled `langgraph.graph.StateGraph` with an in-process
`MemorySaver` checkpointer, keyed by `thread_id` — each conversation
(one per Streamlit session, one per CLI run) gets its own persisted
message history, last-KB-topic, and last-ticket-referenced, with zero
manual session bookkeeping in the app layer.

## Setup

```bash
cd supportgenie
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in what you want to override

# UI — enterprise support console (Dashboard + Tickets + New Ticket +
# Ticket Detail + Ask Support + Knowledge Base + Export, Streamlit
# multi-page app; pages/ is auto-discovered)
streamlit run app.py

# or terminal chat
python3 cli.py

# standalone ingestion (run whenever the KB changes; see "Ingestion" below)
python3 ingest.py
```

Works with **zero configuration**: no Pinecone account, no LLM API key, no
local model server required. Every external dependency degrades
gracefully to a locally-testable fallback — see below for exactly what
that means and how to go from "runs anywhere" to "wired to real infra."

## Project layout

```
supportgenie/
├── data/
│   ├── kb_seed/support_kb.json      # seed knowledge base (13 articles)
│   └── uploads/                     # drop your own .pdf/.docx/.txt/.md here
├── ingest.py                        # standalone ingestion pipeline (CLI)
├── app.py                           # Streamlit — Dashboard (multi-page home)
├── pages/                           # enterprise support console (Streamlit multi-page)
│   ├── 1_Tickets.py                  # searchable/sortable/filterable ticket list
│   ├── 2_New_Ticket.py               # full ticket creation form + duplicate detection
│   ├── 3_Ticket_Detail.py            # details / activity timeline / notes / suggested resolution
│   ├── 4_Ask_Support.py              # the original RAG chat, rebranded (no AI/LLM wording)
│   ├── 5_Knowledge_Base.py           # top-3 KB search + article browser
│   └── 6_Export.py                   # CSV / JSON / PDF export
├── ui/                               # shared UI package used by every page
│   ├── theme.py                      # dark theme CSS + priority/status badge colors
│   ├── state.py                      # cached agent singleton + session-state helpers
│   ├── components.py                 # stat cards, ticket rows, timeline, notes, confidence bar
│   └── export.py                     # to_csv_bytes / to_json_bytes / to_pdf_bytes
├── cli.py                           # terminal chat client
├── .env.example
└── supportgenie/
    ├── config.py                    # all env-configurable settings, one place
    ├── agent.py                     # thin façade: builds + exposes the graph
    ├── llm.py                       # chat model resolution (Ollama-first)
    ├── rag/
    │   ├── chunking.py               # article loading + RecursiveCharacterTextSplitter chunking
    │   ├── loaders.py                # PDF/.docx/.txt/.md → KB-shaped Documents
    │   ├── vector_store.py          # Pinecone / in-memory factory, indexes chunks
    │   └── hybrid_retriever.py      # BM25 + vector over chunks, fused via RRF (custom BaseRetriever)
    ├── ticketing/
    │   ├── store.py                 # Ticket domain model + in-memory store
    │   └── tools.py                 # LangChain @tool wrappers around the store
    └── graph/
        ├── state.py                 # AgentState (TypedDict, LangGraph reducers)
        ├── intent.py                # regex intent classifier + extractors
        ├── nodes.py                 # one function per graph node
        └── build_graph.py           # StateGraph wiring + MemorySaver checkpointer
```

## How it works

### Chunking — the KB is indexed as passages, not whole articles

Earlier versions of this project embedded each KB entry whole, one vector
per FAQ. That's closer to a lookup table than to RAG: real support
articles cover multiple sub-topics (symptoms, causes, several distinct
fixes, edge cases), and indexing the whole thing as a single chunk means a
query about one specific cause has to compete, at the embedding level,
against every other paragraph in that same article — and a citation
always points at the entire article rather than the passage that actually
answered the question.

`rag/chunking.py` fixes this: the 13 KB entries were rewritten as full
support articles (~300 words / 4 paragraphs each — symptoms, causes,
resolution steps, edge cases), then `load_and_chunk_kb()` splits each one
with LangChain's `RecursiveCharacterTextSplitter` (chunk size ~1100 chars,
150-char overlap, splitting on paragraph breaks first, then sentences,
then words) — producing **30 chunks from 13 articles**, 2-3 per article.
Those chunks, not the articles, are what gets embedded and indexed (see
below). You can see this working directly: asking about JIT provisioning
specifically retrieves the one paragraph of the SSO article that discusses
JIT provisioning, not the paragraph about certificate rotation or
attribute mapping from the same article — verified in testing by checking
which `chunk_id` (`faq_04_chunk1` vs `faq_04_chunk0`) actually got
retrieved for different SSO-related queries.

Chunk-level hits are collapsed back to unique *source articles* before
being returned (keeping each source's best-scoring chunk) — both because
the exercise spec asks for "top-3 snippets/sources per query," and because
citing the same article multiple times for multiple passages is worse UX
than one citation per distinct, well-grounded source.

### Bring your own file — PDF / .docx / .txt / .md

Drop any supported file into `data/uploads/` and it's indexed *alongside*
the seed KB automatically, next time the app/CLI starts (or run
`python3 ingest.py` to push it into Pinecone directly). `rag/loaders.py`
extracts text and reshapes it into the same `Document(page_content,
metadata={"id","title"})` shape the seed KB uses, so it goes through the
identical chunk → embed → index → hybrid-retrieve pipeline — no separate
code path, no separate retriever.

One deliberate design choice: unlike the seed KB (one "article" = one FAQ
topic), an uploaded file is split **one article per PDF page** (or per
~1800-char section for `.docx`/`.txt`/`.md`), not one article for the
whole file. That's because the citation-dedup step collapses multiple
chunk hits from the same source down to a single citeable passage — right
for a short FAQ entry, wrong for a 30-page reference document where page 4
and page 17 are genuinely different topics and both should be independently
citeable. Citations from an uploaded file look like
`[NVIDIA_NCP-AAI_DetailedNotes_1_p03]` — traceable back to the exact page.

This was tested end-to-end against a real 33-page PDF (NVIDIA's NCP-AAI
certification study notes) sitting in `data/uploads/` in this submission:
questions like "what makes AI agentic vs. traditional one-shot AI?"
correctly retrieve and cite the specific page discussing that, alongside
the seed KB's support questions still working normally in the same
conversation. One honest limitation worth calling out: in this
submission's offline/no-LLM environment, the answer is the retrieved
passage verbatim (extractive fallback) — retrieval correctly surfaces all
3 relevant pages, but without a real LLM in the loop (Ollama/API key) it
can't *synthesize* across them, e.g. a query whose exact answer is stated
via an "EXAM TIP" callout on the #2-ranked page rather than the #1-ranked
one will show the #1 page's text, even though the right page is present
and correctly cited. Wiring up Ollama removes this limitation entirely,
since the chat model gets all retrieved chunks in its prompt and answers
from across them, not just the top one.

### Retrieval — Pinecone-backed hybrid search (BM25 + semantic)

`rag/vector_store.py` builds a LangChain `VectorStore` over the chunks
(each chunk is its own vector, with `source_id`/`chunk_index` metadata):

- **Production:** if `PINECONE_API_KEY` is set, connects to (creating, if
  needed, as a serverless index) a real Pinecone index via
  `langchain-pinecone`'s `PineconeVectorStore`, and idempotently upserts
  the KB using deterministic ids (`faq_01`, ...) so re-running ingestion
  never duplicates vectors.
- **Fallback:** LangChain's `InMemoryVectorStore` (brute-force cosine
  similarity, in RAM). Zero signup, resets on process restart. **This is
  what's active by default in this submission** — no Pinecone account was
  provisioned for the exercise. Flip it on with one env var:
  `PINECONE_API_KEY=...` (see `.env.example`); nothing else in the code
  changes, because both branches return the same `VectorStore` interface.

`rag/hybrid_retriever.py` implements `HybridRetriever`, a custom
`langchain_core.retrievers.BaseRetriever` combining:

- **BM25** (`langchain_community.retrievers.BM25Retriever`, wrapping
  `rank_bm25`) — lexical/keyword ranking, strong on exact jargon ("SSO",
  "CSV", "2FA"). The tokenizer stems tokens (`nltk.PorterStemmer`) before
  indexing/scoring, which fixed a real bug found during testing: on a
  small (30-chunk) corpus, BM25's IDF weighting is easily skewed by a
  single coincidental exact-token match — a query for "this **SSO
  issue**" (singular) was losing to an unrelated chunk that happened to
  mention "issue" twice, because the actually-relevant chunk's title says
  "SSO Login **Issues**" (plural), and unstemmed BM25 treats those as
  unrelated tokens. Stemming both to `issu` fixed it without needing to
  lean on the semantic signal to compensate for a lexical false positive.
- **Semantic** (whatever `VectorStore` `rag/vector_store.py` built —
  Pinecone or in-memory — over `sentence-transformers/all-MiniLM-L6-v2`
  embeddings) — handles paraphrases with little lexical overlap ("my app
  keeps crashing" → "Mobile App Crash on Login").
- **Reciprocal Rank Fusion (RRF)**, `score = Σ 1/(k + rank)` with `k=60`,
  combining rank order rather than raw scores — avoids normalizing BM25
  (unbounded) against cosine similarity ([-1,1]).

**Why a hand-written `BaseRetriever` instead of
`langchain.retrievers.EnsembleRetriever`:** this project runs modern
LangChain (1.x). `EnsembleRetriever` lived in the legacy `langchain` 0.3.x
package and wasn't carried forward as-is into the 1.x retriever surface.
Rather than pin the whole stack back a year to get one convenience class,
`HybridRetriever` implements the same RRF algorithm directly — fully
LangChain-native (it's a `BaseRetriever`/`Runnable`, usable with
`.invoke()`, composable in LCEL chains) — and additionally surfaces the
per-method scores in `Document.metadata` (`bm25_score`, `semantic_score`),
which `EnsembleRetriever` doesn't expose and the agent's confidence
filtering genuinely needs: RRF's rank-based scoring compresses rank-1/2/3
into a narrow band by construction, so citation-noise filtering
(`graph/nodes.py`) and "is there a confident answer at all"
(`HybridRetriever.has_confident_match`) both check the underlying
per-method scores instead of the fused RRF score.

### Ingestion

`ingest.py` is a standalone script, separate from the serving app — the
production pattern being: re-run ingestion as a one-off job/CI step
whenever the KB changes, so the app itself never pays an embedding/upsert
cost or needs write access to the index. Against the in-memory fallback
(nothing to persist between processes) `SupportGenieAgent` also runs the
same idempotent ingestion inline at startup; against real Pinecone, that
inline step becomes a no-op once `ingest.py` has already populated the
index (`describe_index_stats().total_vector_count > 0`).

### Orchestration — LangGraph

`graph/build_graph.py` compiles a `StateGraph` (`graph/state.py` defines
`AgentState`) with one node per intent (`graph/nodes.py`) and a single
conditional entry edge (`graph/intent.py` → `route()`). Routing is
deterministic regex matching, not LLM tool-calling — for a small, fixed
tool surface (7 ticket ops + RAG) a misrouted "delete" vs "resolve" is a
correctness bug, not a style preference, and a regex router is
unit-testable without any model and behaves identically whether the RAG
node ends up using a real LLM or the offline extractive fallback. The
ticket tools themselves are still genuine LangChain `@tool` objects with
inferred schemas (`ticketing/tools.py`) — swapping the router for
`llm.bind_tools([...])` + LangGraph's prebuilt `ToolNode` is a contained,
one-file change if a future revision wants the model to choose.

State — message history, the last KB topic discussed, the last ticket
referenced — is checkpointed by an in-process `MemorySaver`, keyed by
`thread_id`. Each Streamlit session / CLI run gets its own `thread_id`
(see `app.py`), so multiple concurrent conversations never leak context
into each other (verified: "escalate it" in a fresh thread with no prior
ticket correctly asks for a ticket id, while the same phrase in a thread
that just created one resolves automatically). For a real multi-instance
deployment, swap `MemorySaver` for `langgraph.checkpoint.postgres.PostgresSaver`
or `SqliteSaver` — same `compile(checkpointer=...)` call site.

### Ticket lifecycle

`ticketing/store.py` is a small domain model (`Ticket` dataclass +
`TicketStore`) that grew from a 4-field prototype into a full enterprise
field set: `ticket_id, title, subject, description, priority, status,
category, assigned_agent, customer_name, customer_email, escalated,
escalation_reason, tags, favorite`, plus a per-ticket `activity` timeline
(`Created`/`Assigned`/`Status Changed`/`Escalated`/`Resolved`/`Reopened`
events with timestamps) and `notes` (internal, agent-authored, timestamped
— shown separately from any customer-facing fields).

Core methods: `create`/`get`/`list`/`update`/`escalate`/`resolve`/
`reopen`/`delete`, plus `suggest_ticket_id`/`is_id_available` (sequential
human-readable ids, `TCK-1000`, `TCK-1001`, ...), `find_similar` (duplicate
detection via `difflib` title/description similarity, surfaced in the New
Ticket form before a ticket is actually created), `toggle_favorite`,
`add_note`, `add_tag`/`remove_tag`, and `stats()`/`high_priority()` for the
dashboard cards. `escalate` bumps priority one level (Low→Medium→High) and
records a reason; ticket ids omitted from a chat message ("escalate it",
"resolve it") still resolve to whichever ticket was last created/mentioned
in that thread.

`ticketing/tools.py` keeps the exercise-mandated LangChain `@tool` surface
— `create_ticket(title, severity, summary)` — as the chat-driven entry
point, internally mapping `severity → priority` and `summary →
description` onto the richer store model, so the original tool signature
and the LangGraph routing in `graph/nodes.py`/`graph/intent.py` are
unchanged; the new fields (customer info, tags, assigned agent, ...) are
only reachable through the New Ticket form, not the chat tool.

`TicketStore` is in-memory (resets on restart) — the one piece of
production hardening intentionally left out of scope for this exercise;
see "What I'd improve" for the swap-in path (SQLite/Postgres/real
ticketing API), which is a single-file change since nothing outside
`store.py` touches storage directly.

## Enterprise support console (UI)

`app.py` + `pages/` form a Streamlit multi-page app — a support-agent
console in the shape of Zendesk/Freshdesk/Jira Service Management, sitting
on top of the same RAG + ticketing backend described above (nothing in
`supportgenie/` changed to support this; the UI only calls the existing
`SupportGenieAgent`/`TicketStore` API plus the two additions —
`TicketStore.stats()`/`find_similar()`/`toggle_favorite()`/`add_note()`/
etc. and `SupportGenieAgent.search_kb()`).

- **Dashboard** (`app.py`) — six stat cards (open/closed/escalated/high
  priority/resolved today/avg resolution time), a High Priority section
  with a count badge, and a Favorite Tickets section (favorites always
  sort first).
- **Tickets** (`pages/1_Tickets.py`) — full list in a scrollable panel,
  search + sort (newest/oldest/priority/status) + a filter panel
  (priority/status/category/escalated/agent/favorites-only), star-to-favorite
  inline.
- **New Ticket** (`pages/2_New_Ticket.py`) — the full field set as a form,
  with an editable/auto-suggested Ticket ID, field validation, and
  duplicate detection: before creating, the form checks `find_similar()`
  and — if a close match exists — shows the existing ticket's id/title/
  status/similarity with "View Existing Ticket" or "Create Anyway".
- **Ticket Detail** (`pages/3_Ticket_Detail.py`) — four tabs: Details
  (all fields, status/agent/tag updates, escalate/resolve/reopen/delete),
  Activity Timeline, Internal Notes (separate from anything customer-
  facing), and Suggested Resolution — the top-3 KB matches for the
  ticket's title+description via `agent.search_kb()`, each with a
  confidence bar and expandable snippet.
- **Ask Support** (`pages/4_Ask_Support.py`) — the original chat/RAG
  interface, rebranded: no "AI-generated"/"LLM"/"Powered by AI" wording
  anywhere in the UI (citations read "Knowledge Base Match: ..."), though
  the underlying LangGraph/LangChain/retrieval implementation is unchanged
  — visible only in the sidebar's collapsed "System diagnostics" panel.
- **Knowledge Base** (`pages/5_Knowledge_Base.py`) — direct search
  against `agent.search_kb()` (top-3 matches with confidence + snippet),
  plus a browser for all seed articles and uploaded-file sections.
- **Export** (`pages/6_Export.py`) — CSV/JSON/PDF, for the entire
  database, a filtered subset, or a single ticket (`ui/export.py`, pandas
  + reportlab).

Shared building blocks live in `ui/`: `theme.py` (dark theme CSS, applied
via `.streamlit/config.toml` for Streamlit-native chrome + injected CSS
for cards/badges/timeline/etc.; consistent priority colors — High=red,
Medium=orange, Low=green — and status colors across every page),
`state.py` (`st.cache_resource`-backed shared `SupportGenieAgent` instance
so every page reuses the same retriever/graph/ticket store instead of
re-initializing per page), and `components.py` (the reusable
`ticket_row`/`stat_card`/`activity_timeline`/`notes_list`/`confidence_bar`
widgets every page renders with).

### LLM backend — open-source first

`llm.py`'s `resolve_chat_model()` tries, in order:

1. **Ollama** (`langchain-ollama`'s `ChatOllama`) — a locally running
   open-source model (llama3.1, qwen2.5, mistral, your pick via
   `OLLAMA_MODEL`). This is the primary, intended path.
2. **Anthropic** / **OpenAI**, only if their API keys are set — optional,
   purely supplementary hosted backends.
3. **None** → the RAG node (`graph/nodes.py`) falls back to a
   deterministic, extractive answer built directly from the retrieved
   chunks. Cannot hallucinate (it only ever echoes retrieved content),
   which is what's active in this submission (no Ollama/API keys
   available in the build/verification environment).

To go live with an open-source model: `ollama pull llama3.1 && ollama
serve`, then just run the app — no code changes.

## Example interactions

| Input | Behavior |
|---|---|
| "How do I reset my password if I lost my phone?" | Retrieves `faq_01`, cites `[faq_01]` |
| "SSO not working for new employees" | Retrieves `faq_04`, cites `[faq_04]` |
| "Open a ticket for this SSO issue with severity high." | Routes to `create_ticket` node, calls the `create_ticket` tool (severity mapped to priority), shows JSON |
| "What are your pricing options?" | Retrieves `faq_03`, cites `[faq_03]` |
| "Escalate it because the CEO is affected" | `escalate_ticket` tool, priority bumps one level |
| "Resolve it" / "Reopen it" / "Delete it" | Corresponding ticket tool |
| "List tickets" / "Show open tickets" | `list_tickets` tool, rendered as a table |
| "What's the weather in Paris?" | Not in KB → explicit fallback message |



