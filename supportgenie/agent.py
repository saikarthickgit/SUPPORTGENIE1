"""SupportGenie agent: a thin façade over the LangGraph app.

This is the one class the UI layers (`app.py`, `cli.py`) talk to. It owns
process construction — load the KB, stand up the (Pinecone or in-memory)
vector store, build the hybrid retriever, resolve a chat model, build the
ticket tools, compile the LangGraph — and exposes a single `chat(message,
thread_id)` call. All conversation/session state itself lives inside the
compiled graph's checkpointer, keyed by `thread_id`; this class holds no
mutable per-conversation state of its own.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage

from .config import settings
from .graph.build_graph import build_graph
from .llm import describe_backend, resolve_chat_model
from .rag.chunking import load_and_chunk_kb
from .rag.hybrid_retriever import build_hybrid_retriever
from .rag.vector_store import build_vector_store, get_embeddings
from .ticketing.store import TicketStore
from .ticketing.tools import build_ticket_tools


@dataclass
class ChatTurn:
    role: str  # "user" | "assistant"
    content: str
    citations: list[str] = field(default_factory=list)
    ticket: dict | None = None
    tickets: list[dict] | None = None


class SupportGenieAgent:
    def __init__(self, kb_path: str | Path | None = None, uploads_dir: str | Path | None = None):
        kb_path = kb_path or settings.kb_path
        uploads_dir = uploads_dir if uploads_dir is not None else settings.uploads_dir
        self.documents, self.chunks = load_and_chunk_kb(kb_path, uploads_dir=uploads_dir)

        embeddings = get_embeddings()
        self.vector_store, self.retrieval_backend = build_vector_store(self.chunks, embeddings)
        self.retriever = build_hybrid_retriever(self.chunks, self.vector_store)

        self.chat_model = resolve_chat_model()
        self.llm_backend = describe_backend(self.chat_model)

        self.ticket_store = TicketStore()
        self.ticket_tools = build_ticket_tools(self.ticket_store)

        self.graph = build_graph(self.retriever, self.chat_model, self.ticket_tools)

    @property
    def retrieval_mode(self) -> str:
        return f"{self.retriever.mode} · vector store: {self.retrieval_backend}"

    def list_tickets(self) -> list[dict]:
        return self.ticket_store.list()

    def search_kb(self, query: str, k: int = 3) -> list[dict]:
        """Direct knowledge-base search, bypassing ticket-intent routing —
        used by the Knowledge Base page to show the top matches for a
        query with a confidence score, independent of the chat flow.
        """
        docs = self.retriever.invoke(query)[:k]
        results = []
        for d in docs:
            confidence = max(d.metadata.get("semantic_score", 0.0), 0.0)
            results.append(
                {
                    "id": d.metadata["id"],
                    "title": d.metadata.get("title", d.metadata["id"]),
                    "snippet": d.page_content[:400],
                    "confidence": round(min(confidence, 1.0) * 100, 1),
                }
            )
        return results

    def chat(self, message: str, thread_id: str = "default") -> ChatTurn:
        config = {"configurable": {"thread_id": thread_id}}
        # Reset the per-turn scratch fields before routing: LangGraph merges
        # this input into the checkpointed state, so whichever node runs
        # next only carries over fields it explicitly sets, and stale
        # citations/ticket payloads from a previous, differently-shaped turn
        # don't leak into this one.
        result = self.graph.invoke(
            {
                "messages": [HumanMessage(content=message)],
                "citations": [],
                "ticket": None,
                "tickets": None,
            },
            config=config,
        )

        last_ai = next(m for m in reversed(result["messages"]) if isinstance(m, AIMessage))
        return ChatTurn(
            role="assistant",
            content=last_ai.content,
            citations=result.get("citations") or [],
            ticket=result.get("ticket"),
            tickets=result.get("tickets"),
        )
