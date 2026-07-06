"""SupportGenie agent: retrieves from the knowledge base, cites sources,
and calls `create_ticket` when the user wants to open one.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .config import settings
from .llm import describe_backend, resolve_chat_model
from .rag import KnowledgeBase, build_knowledge_base
from .tools import create_ticket, set_ticket_status

SYSTEM_PROMPT = """You are SupportGenie, an AI support assistant.
- Retrieve answers from the knowledge base and cite document IDs.
- If the user says "open ticket" or "report issue", call the tool `create_ticket` with title, severity, and summary.
- Be concise, professional, and avoid hallucinations.
- If unsure, say: "That information isn't available in the knowledge base"."""

NOT_FOUND_MSG = "That information isn't available in the knowledge base."

TICKET_TRIGGERS = [
    r"\bopen (a |an )?ticket\b",
    r"\bcreate (a |an )?ticket\b",
    r"\breport (an |a )?issue\b",
]

CLOSE_TRIGGER = re.compile(r"\bclose\b.*\bticket\b", re.IGNORECASE)
REOPEN_TRIGGER = re.compile(r"\breopen\b.*\bticket\b", re.IGNORECASE)
TICKET_ID_PATTERN = re.compile(r"\bT-[0-9A-F]{6}\b", re.IGNORECASE)

VALID_SEVERITIES = ("Critical", "High", "Medium", "Low")


def _wants_ticket(message: str) -> bool:
    low = message.lower()
    return any(re.search(p, low) for p in TICKET_TRIGGERS)


def _extract_ticket_id(message: str) -> str | None:
    match = TICKET_ID_PATTERN.search(message)
    return match.group(0).upper() if match else None


@dataclass
class ChatTurn:
    content: str
    citations: list[dict] = field(default_factory=list)
    ticket: dict | None = None
    needs_ticket_form: bool = False


class SupportGenieAgent:
    def __init__(self, kb_path: str | Path | None = None):
        self.kb: KnowledgeBase = build_knowledge_base(kb_path or settings.kb_path)
        self.chat_model = resolve_chat_model()
        self.llm_backend = describe_backend(self.chat_model)

    def _answer_question(self, message: str) -> ChatTurn:
        hits = self.kb.retrieve(message)
        if not self.kb.has_confident_match(hits):
            return ChatTurn(content=NOT_FOUND_MSG)

        retrieved_ids = [h["id"] for h in hits]
        titles_by_id = {h["id"]: h["title"] for h in hits}

        if self.chat_model is None:
            top = hits[0]
            answer = f"{top['content']} [{top['id']}]"
        else:
            from langchain_core.messages import HumanMessage, SystemMessage

            context = "\n\n".join(f"[{h['id']}] {h['content']}" for h in hits)
            top_id = retrieved_ids[0]
            user_prompt = (
                f"Knowledge base context, ordered from most to least relevant "
                f"to the question:\n{context}\n\n"
                f"User question: {message}\n\n"
                f"Answer using only the context above. Lead with the most "
                f"relevant snippet [{top_id}] — only bring in a lower-ranked "
                "snippet if it covers a detail the top one doesn't. Cite the "
                "id of every snippet you actually draw from, inline like "
                f"[faq_03]. If the context doesn't answer the question, reply "
                f"exactly: \"{NOT_FOUND_MSG}\""
            )
            response = self.chat_model.invoke(
                [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_prompt)]
            )
            answer = response.content
            if not any(f"[{cid}]" in answer for cid in retrieved_ids):
                answer += f" [{retrieved_ids[0]}]"

        
        cited_ids = [cid for cid in retrieved_ids if f"[{cid}]" in answer] or retrieved_ids[:1]
        citations = [{"id": cid, "title": titles_by_id[cid]} for cid in cited_ids]
        return ChatTurn(content=answer, citations=citations)

    def open_ticket(self, title: str, severity: str, summary: str) -> ChatTurn:
        if severity not in VALID_SEVERITIES:
            raise ValueError(f"severity must be one of {VALID_SEVERITIES}, got {severity!r}")
        ticket = create_ticket(title=title, severity=severity, summary=summary)
        reply = f"I've opened ticket **{ticket['ticket_id']}** (severity: {ticket['severity']}) for \"{ticket['title']}\"."
        return ChatTurn(content=reply, ticket=ticket)

    def _set_ticket_status(self, message: str, status: str) -> ChatTurn:
        verb = "close" if status == "Closed" else "reopen"
        ticket_id = _extract_ticket_id(message)
        if not ticket_id:
            return ChatTurn(content=f"Sure — which ticket? Please include its ID, e.g. \"{verb} ticket T-1A2B3C\".")
        try:
            ticket = set_ticket_status(ticket_id, status)
        except ValueError:
            return ChatTurn(content=f"I couldn't find a ticket with ID **{ticket_id}**.")
        past_tense = "closed" if verb == "close" else "reopened"
        return ChatTurn(content=f"I've {past_tense} ticket **{ticket['ticket_id']}** (\"{ticket['title']}\").", ticket=ticket)

    def chat(self, message: str) -> ChatTurn:
        if CLOSE_TRIGGER.search(message):
            return self._set_ticket_status(message, "Closed")
        if REOPEN_TRIGGER.search(message):
            return self._set_ticket_status(message, "Open")
        if _wants_ticket(message):
            return ChatTurn(
                content="Sure — please fill in the title, severity, and summary below to open the ticket.",
                needs_ticket_form=True,
            )
        return self._answer_question(message)
