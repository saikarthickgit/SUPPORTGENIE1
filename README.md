# SupportGenie — Support RAG Agent

A minimal Product Support AI Agent: answers questions from a JSON knowledge
base with citations, and can create/close/reopen support tickets.

- **Retrieval** (`supportgenie/rag.py`) — KB articles embedded with a local
  `sentence-transformers` model, held in LangChain's `InMemoryVectorStore`;
  top-3 cosine-similarity matches per query, with a confidence threshold.

- **LLM** (`supportgenie/llm.py`) — a locally running **Ollama** model if
  available; otherwise falls back to an extractive answer (retrieved text,
  verbatim) so it never hallucinates and always runs with zero API keys.

- **Tickets** (`supportgenie/tools.py`) — persisted to `data/tickets.json`;
  create/close/reopen via chat or the Streamlit dashboard tab.

- **Agent** (`supportgenie/agent.py`) — regex intent routing (ticket vs.
  question) over the two tools above.

## What it does

SupportGenie answers customer support questions by retrieving relevant
articles from a knowledge base and citing the sources it used, and it can
open, close, or reopen support tickets — all through a single chat
interface (Streamlit UI or CLI).

## Features

- **Grounded Q&A with citations** — answers are backed by retrieved KB
  articles (e.g. `[faq_03]`), and the agent explicitly says when it doesn't
  know rather than guessing.
- **Zero-API-key by default** — runs against a local Ollama model if one is
  available, otherwise falls back to returning the top retrieved passage
  verbatim, so it never hallucinates and needs no external API key.
- **Ticket management via chat** — "create a ticket", "close ticket
  T-1A2B3C", or "reopen ticket T-1A2B3C" are all recognized from natural
  language and routed to the ticketing tool.
- **Ticket dashboard** — a Streamlit tab lists every ticket with its
  severity and status, and lets you close/reopen with one click.
- **Two interfaces** — the same agent powers both `streamlit run app.py`
  (chat + dashboard) and `python3 cli.py` (terminal chat).

## Run

```bash
pip install -r requirements.txt
streamlit run app.py   # or: python3 cli.py
```
