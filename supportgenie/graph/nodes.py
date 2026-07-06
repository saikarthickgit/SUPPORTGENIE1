"""LangGraph node implementations.

Each `make_*_node` factory closes over the shared dependencies (the hybrid
retriever, the resolved chat model, the ticket tools) and returns a plain
`state -> partial_state_update` function, which is what `StateGraph.add_node`
expects. Keeping dependency injection at the factory boundary (rather than
importing globals inside each node) is what makes `build_graph.py` the only
place that wires concrete infrastructure to graph logic — nodes.py has zero
imports of Pinecone/Ollama/etc.
"""
from __future__ import annotations

import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from . import intent
from .state import AgentState

SYSTEM_PROMPT = """You are SupportGenie, an AI support assistant.
- Retrieve answers from the knowledge base and cite document IDs.
- If the user says "open ticket" or "report issue", call the tool `create_ticket` with title, severity, and summary.
- If the user asks to escalate, resolve, reopen, delete, or list tickets, call the corresponding ticket tool.
- Be concise, professional, and avoid hallucinations.
- If unsure, say: "That information isn't available in the knowledge base."."""

NOT_FOUND_MSG = "That information isn't available in the knowledge base."


def _last_human_message(state: AgentState) -> str:
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage):
            return msg.content
    return ""


# -- routing (used as the conditional-edge function, not a graph node) -----
def route(state: AgentState) -> str:
    return intent.classify(_last_human_message(state))


# -- RAG -----------------------------------------------------------------
def make_rag_node(retriever, chat_model):
    def rag_node(state: AgentState) -> dict:
        query = _last_human_message(state)
        raw_docs = retriever.invoke(query)

        if not retriever.has_confident_match(raw_docs):
            return {
                "messages": [AIMessage(content=NOT_FOUND_MSG)],
                "citations": [],
            }

        # Keep the top hit, plus any other chunk that's independently
        # strong (not just "top-3 by fused RRF score", which is compressed
        # into a narrow band by construction — see hybrid_retriever.py
        # docstring). Strong semantic similarity is sufficient on its own;
        # a lexical-only match needs a much higher bar *and* some semantic
        # support, since on a 30-chunk corpus a single coincidentally
        # shared word can otherwise produce a high BM25 score for a chunk
        # that has nothing to do with the query (verified during testing:
        # e.g. a CSV-upload query pulling in an SSO chunk purely because
        # both happen to use the word "format"/"file").
        def _is_related(d):
            sem = d.metadata.get("semantic_score", 0)
            bm25 = d.metadata.get("bm25_score", 0)
            return sem >= 0.3 or (bm25 >= 5.0 and sem >= 0.2)

        docs = [raw_docs[0]] + [d for d in raw_docs[1:] if _is_related(d)]
        citations = [d.metadata["id"] for d in docs]

        if chat_model is None:
            # Each `d` is a retrieved *chunk* (a passage from within a KB
            # article), not the whole article — only chunk_index 0 still
            # carries the "Title. " prefix baked in from chunking.py, so
            # only strip it there rather than assuming every chunk has it.
            def _passage(d):
                text = d.page_content
                if d.metadata.get("chunk_index") == 0:
                    text = text.split(". ", 1)[-1]
                return text

            primary = docs[0]
            answer = f"{_passage(primary)} [{primary.metadata['id']}]"
            for d in docs[1:]:
                answer += f" Related: {_passage(d)} [{d.metadata['id']}]"
        else:
            context = "\n\n".join(f"[{d.metadata['id']}] {d.page_content}" for d in docs)
            user_prompt = (
                f"Knowledge base context:\n{context}\n\n"
                f"User question: {query}\n\n"
                "Answer using only the context above. Cite the document id(s) you "
                "used inline like [faq_03]. If the context doesn't answer the "
                f"question, reply exactly: \"{NOT_FOUND_MSG}\""
            )
            response = chat_model.invoke([SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_prompt)])
            answer = response.content
            if not any(f"[{cid}]" in answer for cid in citations):
                answer += f" [{citations[0]}]"

        return {
            "messages": [AIMessage(content=answer)],
            "citations": citations,
            "last_topic_doc_id": docs[0].metadata["id"],
        }

    return rag_node


# -- ticket lifecycle nodes -------------------------------------------------
def make_create_ticket_node(tools, retriever):
    def create_ticket_node(state: AgentState) -> dict:
        message = _last_human_message(state)
        severity = intent.extract_severity(message)

        own_docs = retriever.invoke(message)
        if retriever.has_confident_match(own_docs):
            topic_id, topic_title = own_docs[0].metadata["id"], own_docs[0].metadata["title"]
        elif state.get("last_topic_doc_id"):
            topic_id = state["last_topic_doc_id"]
            topic_title = next(
                (d.metadata["title"] for d in retriever.documents if d.metadata["id"] == topic_id), None
            )
        else:
            topic_id, topic_title = None, None

        if topic_title:
            title, summary = topic_title, f"User reported an issue related to '{topic_title}'. Context: {message.strip()}"
        else:
            cleaned = re.sub(r"[\.\!\?]+$", "", message.strip())
            title = (cleaned[:60] + "...") if len(cleaned) > 60 else cleaned
            summary = message.strip()

        ticket = tools["create_ticket"].invoke({"title": title, "severity": severity, "summary": summary})
        reply = f"I've opened ticket **{ticket['ticket_id']}** (priority: {ticket['priority']}) for \"{ticket['title']}\"."
        return {"messages": [AIMessage(content=reply)], "ticket": ticket, "last_ticket_id": ticket["ticket_id"]}

    return create_ticket_node


def _resolve_ticket_id(state: AgentState, message: str, tools: dict | None = None) -> str | None:
    ticket_id = intent.extract_ticket_id(message)
    if ticket_id:
        return ticket_id
    # Custom ticket ids (the New Ticket form allows any free-text id, not
    # just the suggested TCK-#### shape) won't match the strict regex above,
    # so fall back to a whole-word, case-insensitive match against ids that
    # actually exist in the store.
    if tools is not None:
        low = message.lower()
        for ticket in tools["list_tickets"].invoke({"status": None}):
            if re.search(rf"\b{re.escape(ticket['ticket_id'].lower())}\b", low):
                return ticket["ticket_id"]
    return state.get("last_ticket_id")


def make_escalate_node(tools):
    def node(state: AgentState) -> dict:
        message = _last_human_message(state)
        ticket_id = _resolve_ticket_id(state, message, tools)
        if not ticket_id:
            return {"messages": [AIMessage(content="Which ticket should I escalate? Please include the ticket id (e.g. T-1A2B3C).")]}
        reason = intent.extract_reason(message)
        result = tools["escalate_ticket"].invoke({"ticket_id": ticket_id, "reason": reason})
        if "error" in result:
            return {"messages": [AIMessage(content=result["error"])]}
        reply = f"Escalated **{result['ticket_id']}** to priority **{result['priority']}**."
        return {"messages": [AIMessage(content=reply)], "ticket": result, "last_ticket_id": result["ticket_id"]}

    return node


def make_resolve_node(tools):
    def node(state: AgentState) -> dict:
        ticket_id = _resolve_ticket_id(state, _last_human_message(state), tools)
        if not ticket_id:
            return {"messages": [AIMessage(content="Which ticket should I resolve? Please include the ticket id (e.g. T-1A2B3C).")]}
        result = tools["resolve_ticket"].invoke({"ticket_id": ticket_id})
        if "error" in result:
            return {"messages": [AIMessage(content=result["error"])]}
        return {"messages": [AIMessage(content=f"Marked **{result['ticket_id']}** as Resolved.")], "ticket": result}

    return node


def make_reopen_node(tools):
    def node(state: AgentState) -> dict:
        ticket_id = _resolve_ticket_id(state, _last_human_message(state), tools)
        if not ticket_id:
            return {"messages": [AIMessage(content="Which ticket should I reopen? Please include the ticket id (e.g. T-1A2B3C).")]}
        result = tools["reopen_ticket"].invoke({"ticket_id": ticket_id})
        if "error" in result:
            return {"messages": [AIMessage(content=result["error"])]}
        return {"messages": [AIMessage(content=f"Reopened **{result['ticket_id']}**.")], "ticket": result}

    return node


def make_delete_node(tools):
    def node(state: AgentState) -> dict:
        ticket_id = _resolve_ticket_id(state, _last_human_message(state), tools)
        if not ticket_id:
            return {"messages": [AIMessage(content="Which ticket should I delete? Please include the ticket id (e.g. T-1A2B3C).")]}
        result = tools["delete_ticket"].invoke({"ticket_id": ticket_id})
        if "error" in result:
            return {"messages": [AIMessage(content=result["error"])]}
        reply = f"Deleted ticket **{result['ticket_id']}** (\"{result['title']}\")."
        update = {"messages": [AIMessage(content=reply)], "ticket": result}
        if state.get("last_ticket_id") == result["ticket_id"]:
            update["last_ticket_id"] = None
        return update

    return node


def make_list_node(tools):
    def node(state: AgentState) -> dict:
        message = _last_human_message(state).lower()
        status = "Open" if "open" in message else ("Resolved" if "resolved" in message or "closed" in message else None)
        result = tools["list_tickets"].invoke({"status": status})
        reply = f"Found {len(result)} ticket(s)." if result else "No tickets found."
        return {"messages": [AIMessage(content=reply)], "tickets": result}

    return node


def make_get_node(tools):
    def node(state: AgentState) -> dict:
        message = _last_human_message(state)
        ticket_id = _resolve_ticket_id(state, message, tools)
        if not ticket_id:
            result = tools["list_tickets"].invoke({"status": None})
            reply = f"Found {len(result)} ticket(s)." if result else "No tickets found."
            return {"messages": [AIMessage(content=reply)], "tickets": result}
        result = tools["get_ticket"].invoke({"ticket_id": ticket_id})
        if "error" in result:
            return {"messages": [AIMessage(content=result["error"])]}
        reply = f"**{result['ticket_id']}** — {result['title']} · {result['priority']} · {result['status']}"
        return {"messages": [AIMessage(content=reply)], "ticket": result}

    return node
