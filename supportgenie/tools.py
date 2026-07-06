
from __future__ import annotations

import json
import uuid
from pathlib import Path

from .config import settings


def _tickets_path() -> Path:
    return Path(settings.tickets_path)


def list_tickets() -> list[dict]:
    path = _tickets_path()
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def create_ticket(title, severity, summary):
    ticket = {
        "ticket_id": f"T-{uuid.uuid4().hex[:6].upper()}",
        "title": title,
        "severity": severity,
        "summary": summary,
        "status": "Open",
    }
    path = _tickets_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tickets = list_tickets()
    tickets.append(ticket)
    path.write_text(json.dumps(tickets, indent=2), encoding="utf-8")
    return ticket


def set_ticket_status(ticket_id: str, status: str) -> dict:
    tickets = list_tickets()
    for ticket in tickets:
        if ticket["ticket_id"] == ticket_id:
            ticket["status"] = status
            _tickets_path().write_text(json.dumps(tickets, indent=2), encoding="utf-8")
            return ticket
    raise ValueError(f"no ticket found with id {ticket_id!r}")
