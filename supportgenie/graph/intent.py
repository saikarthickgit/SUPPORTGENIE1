"""Deterministic (regex-based) intent routing for the LangGraph conditional
edge out of the entry node.

Why rule-based instead of an LLM-driven router / tool-calling loop: the
tool surface is small and fixed (7 ticket operations + RAG), and a
misrouted "delete" vs "resolve" is a correctness bug, not a style
preference. A regex router is deterministic, unit-testable without any
model, and works identically whether the RAG node ends up using a real
LLM or the offline extractive fallback. The ticket tools themselves are
still genuine LangChain `@tool` objects (see `ticketing/tools.py`) with
proper schemas — swapping this router for `llm.bind_tools([...])` +
LangGraph's prebuilt `ToolNode` is a contained change to this one file if
a future revision wants the model to choose.
"""
from __future__ import annotations

import re

# Shared fragment matching a bare ticket id (e.g. "TCK-1001" or "T-1A2B3C").
# Lowercase because `_matches` lowercases the message before testing these
# patterns against it. Lets lifecycle verbs be recognized whether or not the
# user also says the word "ticket" (e.g. "close TCK-1001" as well as "close
# ticket TCK-1001").
_TICKET_ID_FRAGMENT = r"(?:tck-[0-9]+|t-[0-9a-f]{6})"

CREATE_TRIGGERS = [
    r"\bopen (a |an )?ticket\b",
    r"\breport (an |a )?issue\b",
    r"\bfile (a |an )?ticket\b",
    r"\braise (a |an )?ticket\b",
    r"\bcreate (a |an )?ticket\b",
    r"\bsubmit (a |an )?ticket\b",
    r"\blog (a |an )?bug\b",
]
ESCALATE_TRIGGERS = [
    r"\bescalate\b",
    r"\bbump (the |its )?severity\b",
    r"\bmake (this |it )?(more )?urgent\b",
]
DELETE_TRIGGERS = [
    r"\bdelete (a |an |the )?ticket\b",
    r"\bremove (a |an |the )?ticket\b",
    r"\bcancel (a |an |the )?ticket\b",
    r"\b(delete|remove|cancel) (it|this|that)\b",
    rf"\b(delete|remove|cancel)\s+{_TICKET_ID_FRAGMENT}\b",
]
RESOLVE_TRIGGERS = [
    r"\bresolve (a |an |the )?ticket\b",
    r"\bclose (a |an |the )?ticket\b",
    r"\bmark (a |an |the |this |it )?(as )?(ticket )?(resolved|done|closed)\b",
    r"\b(resolve|close) (it|this|that)\b",
    rf"\b(resolve|close)\s+{_TICKET_ID_FRAGMENT}\b",
]
REOPEN_TRIGGERS = [
    r"\breopen (a |an |the )?ticket\b",
    r"\breopen (it|this|that)\b",
    rf"\breopen\s+{_TICKET_ID_FRAGMENT}\b",
]
LIST_TRIGGERS = [
    r"\blist (my |all |open )?tickets\b",
    r"\bshow (me )?(my |all |open )?tickets\b",
    r"\bwhat tickets\b",
]
GET_TRIGGERS = [
    r"\b(ticket )?status\b",
    r"\bcheck (on )?ticket\b",
    r"\bget ticket\b",
]

SEVERITY_KEYWORDS = {
    "Critical": ["critical", "urgent", "blocker", "down", "outage"],
    "High": ["high", "severe", "major"],
    "Medium": ["medium", "moderate"],
    "Low": ["low", "minor", "trivial", "cosmetic"],
}

TICKET_ID_RE = re.compile(r"\b(?:TCK-[0-9]+|T-[0-9A-Fa-f]{6})\b")

# Priority order matters: check the most specific ticket-lifecycle intents
# before the generic "create" trigger, so e.g. "escalate ticket T-ABC123"
# never falls through to create-ticket.
ROUTES: list[tuple[str, list[str]]] = [
    ("escalate_ticket", ESCALATE_TRIGGERS),
    ("delete_ticket", DELETE_TRIGGERS),
    ("resolve_ticket", RESOLVE_TRIGGERS),
    ("reopen_ticket", REOPEN_TRIGGERS),
    ("list_tickets", LIST_TRIGGERS),
    ("get_ticket", GET_TRIGGERS),
    ("create_ticket", CREATE_TRIGGERS),
]


def _matches(text: str, patterns: list[str]) -> bool:
    low = text.lower()
    return any(re.search(p, low) for p in patterns)


def classify(message: str) -> str:
    for route_name, patterns in ROUTES:
        if _matches(message, patterns):
            return route_name
    return "answer_question"


def extract_severity(message: str) -> str:
    text = message.lower()
    for severity, keywords in SEVERITY_KEYWORDS.items():
        if any(kw in text for kw in keywords):
            return severity
    return "Medium"


def extract_ticket_id(message: str) -> str | None:
    m = TICKET_ID_RE.search(message.upper())
    return m.group(0) if m else None


def extract_reason(message: str) -> str | None:
    m = re.search(r"(?:because|since|reason:)\s*(.+)", message, re.IGNORECASE)
    return m.group(1).strip() if m else None
