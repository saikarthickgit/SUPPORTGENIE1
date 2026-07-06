"""LangChain `@tool`-decorated wrappers around `TicketStore`.

`create_ticket(title, severity, summary)` keeps the exact signature the
original exercise spec asks for (`title`/`severity`/`summary`), translated
internally onto the richer `TicketStore.create()` model: `severity` maps
onto the store's `priority` field (Critical/High collapse to "High" — the
UI's 3-color Low/Medium/High priority scale), and `summary` becomes the
ticket's `description`. Callers that want the full field set (category,
customer info, tags, custom id, ...) should call `TicketStore.create()`
directly, which the New Ticket UI page does — these `@tool` wrappers are
specifically the surface the chat agent uses.
"""
from __future__ import annotations

from langchain_core.tools import tool

from .store import TicketNotFound, TicketStore

_SEVERITY_TO_PRIORITY = {
    "Critical": "High",
    "High": "High",
    "Medium": "Medium",
    "Low": "Low",
}


def build_ticket_tools(store: TicketStore) -> dict[str, object]:
    """Return a dict of name -> LangChain tool, all bound to `store`."""

    @tool
    def create_ticket(title: str, severity: str, summary: str) -> dict:
        """Create a new support ticket.

        Args:
            title: Short, human-readable ticket title (usually the KB topic
                the user was asking about, e.g. "SSO Login Issues").
            severity: One of Low, Medium, High, Critical.
            summary: A 1-2 sentence description of the reported issue,
                including the user's own words where useful.
        """
        priority = _SEVERITY_TO_PRIORITY.get(severity, "Medium")
        return store.create(title=title, priority=priority, description=summary, subject=title)

    @tool
    def get_ticket(ticket_id: str) -> dict:
        """Look up a single ticket by id (e.g. "TCK-1001")."""
        try:
            return store.get(ticket_id)
        except TicketNotFound:
            return {"error": f"Ticket {ticket_id} not found."}

    @tool
    def list_tickets(status: str | None = None) -> list[dict]:
        """List tickets, optionally filtered by status ("Open" or "Resolved")."""
        return store.list(status=status)

    @tool
    def escalate_ticket(ticket_id: str, reason: str | None = None) -> dict:
        """Escalate a ticket's priority by one level (Low->Medium->High).

        Args:
            ticket_id: The ticket to escalate, e.g. "TCK-1001".
            reason: Optional free-text reason for the escalation.
        """
        try:
            return store.escalate(ticket_id, reason=reason)
        except TicketNotFound:
            return {"error": f"Ticket {ticket_id} not found."}

    @tool
    def resolve_ticket(ticket_id: str) -> dict:
        """Mark a ticket as Resolved."""
        try:
            return store.resolve(ticket_id)
        except TicketNotFound:
            return {"error": f"Ticket {ticket_id} not found."}

    @tool
    def reopen_ticket(ticket_id: str) -> dict:
        """Reopen a previously resolved ticket."""
        try:
            return store.reopen(ticket_id)
        except TicketNotFound:
            return {"error": f"Ticket {ticket_id} not found."}

    @tool
    def delete_ticket(ticket_id: str) -> dict:
        """Permanently delete a ticket."""
        try:
            return store.delete(ticket_id)
        except TicketNotFound:
            return {"error": f"Ticket {ticket_id} not found."}

    tools = [
        create_ticket,
        get_ticket,
        list_tickets,
        escalate_ticket,
        resolve_ticket,
        reopen_ticket,
        delete_ticket,
    ]
    return {t.name: t for t in tools}
