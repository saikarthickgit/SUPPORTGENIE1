"""Ticket domain model + in-memory store.

Expanded from the original create/escalate/resolve/reopen/delete lifecycle
into a full support-ticket record (subject, description, priority,
status, category, assignment, customer info, tags, activity timeline,
internal notes) so the UI layer can present something closer to a real
helpdesk (Zendesk/Freshdesk/Jira Service Management) than a chat demo.

Still in-memory / single-process (resets on restart) — see README for the
SQLite/Postgres swap-in path. Every public method here is storage-agnostic
in its signature, so that swap touches only this file.
"""
from __future__ import annotations

import difflib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

PRIORITIES = ["Low", "Medium", "High"]
STATUSES = ["Open", "In Progress", "Resolved", "Closed"]
DEFAULT_CATEGORIES = ["General", "Billing", "Login", "API", "Bug", "Mobile", "Integration"]

OPEN_STATUS = "Open"
RESOLVED_STATUS = "Resolved"

# Title/description similarity ratio (difflib) above which a new ticket is
# flagged as a possible duplicate of an existing one.
DUPLICATE_SIMILARITY_THRESHOLD = 0.6


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _now_dt() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class ActivityEvent:
    timestamp: str
    event: str  # "Created" | "Assigned" | "Status Changed" | "Escalated" | "Resolved" | "Reopened" | "Updated"
    detail: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Note:
    timestamp: str
    author: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Ticket:
    ticket_id: str
    title: str
    subject: str = ""
    description: str = ""
    priority: str = "Medium"  # Low | Medium | High
    status: str = OPEN_STATUS  # Open | In Progress | Resolved | Closed
    category: str = "General"
    assigned_agent: str | None = None
    customer_name: str | None = None
    customer_email: str | None = None
    escalated: bool = False
    escalation_reason: str | None = None
    tags: list[str] = field(default_factory=list)
    favorite: bool = False
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    activity: list[dict] = field(default_factory=list)
    notes: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def resolution_seconds(self) -> float | None:
        """Seconds between creation and resolution, if resolved."""
        if self.status != RESOLVED_STATUS:
            return None
        try:
            created = datetime.fromisoformat(self.created_at)
            updated = datetime.fromisoformat(self.updated_at)
            return (updated - created).total_seconds()
        except ValueError:
            return None


class TicketNotFound(KeyError):
    pass


class DuplicateTicketId(ValueError):
    pass


class TicketStore:
    def __init__(self):
        self._tickets: dict[str, Ticket] = {}
        self._counter = 1000

    # -- id generation -----------------------------------------------------
    def suggest_ticket_id(self) -> str:
        """Next unused sequential id, e.g. TCK-1001. Purely a suggestion —
        callers (the create form, or the chat tool) may supply any unique
        string instead.
        """
        candidate = f"TCK-{self._counter}"
        while candidate in self._tickets:
            self._counter += 1
            candidate = f"TCK-{self._counter}"
        return candidate

    def is_id_available(self, ticket_id: str) -> bool:
        return bool(ticket_id) and ticket_id.upper() not in self._tickets

    # -- duplicate detection -------------------------------------------------
    def find_similar(self, title: str, description: str = "", limit: int = 3) -> list[dict]:
        """Returns existing tickets whose title/description closely match
        the given text, most-similar first, each tagged with a `similarity`
        score in [0, 1]. Used by the New Ticket form to warn before
        creating what looks like a duplicate.
        """
        scored = []
        for ticket in self._tickets.values():
            title_sim = difflib.SequenceMatcher(None, title.lower(), ticket.title.lower()).ratio()
            desc_sim = (
                difflib.SequenceMatcher(None, description.lower(), ticket.description.lower()).ratio()
                if description and ticket.description
                else 0.0
            )
            score = max(title_sim, desc_sim)
            if score >= DUPLICATE_SIMILARITY_THRESHOLD:
                scored.append((score, ticket))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [{"similarity": round(score, 2), **t.to_dict()} for score, t in scored[:limit]]

    # -- activity ------------------------------------------------------------
    def _log(self, ticket: Ticket, event: str, detail: str = ""):
        ticket.activity.append(ActivityEvent(timestamp=_now(), event=event, detail=detail).to_dict())

    # -- create --------------------------------------------------------------
    def create(
        self,
        title: str,
        priority: str = "Medium",
        description: str = "",
        *,
        ticket_id: str | None = None,
        subject: str = "",
        status: str = OPEN_STATUS,
        category: str = "General",
        assigned_agent: str | None = None,
        customer_name: str | None = None,
        customer_email: str | None = None,
        escalated: bool = False,
        escalation_reason: str | None = None,
        tags: list[str] | None = None,
    ) -> dict:
        tid = (ticket_id or self.suggest_ticket_id()).strip()
        if not tid:
            raise ValueError("Ticket ID cannot be empty.")
        if tid.upper() in self._tickets:
            raise DuplicateTicketId(tid)

        ticket = Ticket(
            ticket_id=tid.upper(),
            title=title,
            subject=subject or title,
            description=description,
            priority=priority if priority in PRIORITIES else "Medium",
            status=status,
            category=category or "General",
            assigned_agent=assigned_agent,
            customer_name=customer_name,
            customer_email=customer_email,
            escalated=escalated,
            escalation_reason=escalation_reason,
            tags=tags or [],
        )
        self._log(ticket, "Created", f"Priority {ticket.priority}, category {ticket.category}")
        if escalated:
            self._log(ticket, "Escalated", escalation_reason or "")
        self._tickets[ticket.ticket_id] = ticket
        return ticket.to_dict()

    # -- read ------------------------------------------------------------
    def get(self, ticket_id: str) -> dict:
        ticket = self._tickets.get(ticket_id.upper())
        if not ticket:
            raise TicketNotFound(ticket_id)
        return ticket.to_dict()

    def _get_obj(self, ticket_id: str) -> Ticket:
        ticket = self._tickets.get(ticket_id.upper())
        if not ticket:
            raise TicketNotFound(ticket_id)
        return ticket

    def list(
        self,
        status: str | None = None,
        priority: str | None = None,
        category: str | None = None,
        escalated: bool | None = None,
        assigned_agent: str | None = None,
        search: str | None = None,
        favorites_only: bool = False,
        sort_by: str = "newest",  # newest | oldest | priority | status
    ) -> list[dict]:
        tickets = list(self._tickets.values())

        if status:
            tickets = [t for t in tickets if t.status == status]
        if priority:
            tickets = [t for t in tickets if t.priority == priority]
        if category:
            tickets = [t for t in tickets if t.category == category]
        if escalated is not None:
            tickets = [t for t in tickets if t.escalated == escalated]
        if assigned_agent:
            tickets = [t for t in tickets if t.assigned_agent == assigned_agent]
        if favorites_only:
            tickets = [t for t in tickets if t.favorite]
        if search:
            q = search.lower()
            tickets = [
                t for t in tickets
                if q in t.ticket_id.lower()
                or q in t.title.lower()
                or q in t.subject.lower()
                or q in t.description.lower()
                or q in (t.customer_name or "").lower()
                or q in (t.customer_email or "").lower()
                or q in t.category.lower()
                or any(q in tag.lower() for tag in t.tags)
            ]

        priority_rank = {"High": 0, "Medium": 1, "Low": 2}
        status_rank = {"Open": 0, "In Progress": 1, "Resolved": 2, "Closed": 3}
        if sort_by == "oldest":
            tickets.sort(key=lambda t: t.created_at)
        elif sort_by == "priority":
            tickets.sort(key=lambda t: (priority_rank.get(t.priority, 9), t.created_at), reverse=False)
        elif sort_by == "status":
            tickets.sort(key=lambda t: (status_rank.get(t.status, 9), t.created_at))
        else:  # newest (default)
            tickets.sort(key=lambda t: t.created_at, reverse=True)

        # Favorites always first, regardless of sort — spec requirement.
        tickets.sort(key=lambda t: not t.favorite)

        return [t.to_dict() for t in tickets]

    def high_priority(self) -> list[dict]:
        return self.list(priority="High", sort_by="newest")

    # -- update ------------------------------------------------------------
    def update(self, ticket_id: str, **fields) -> dict:
        ticket = self._get_obj(ticket_id)
        changed = []
        for key, value in fields.items():
            if hasattr(ticket, key) and value is not None and getattr(ticket, key) != value:
                if key == "status":
                    self._log(ticket, "Status Changed", f"{ticket.status} → {value}")
                setattr(ticket, key, value)
                changed.append(key)
        if changed:
            ticket.updated_at = _now()
        return ticket.to_dict()

    def assign(self, ticket_id: str, agent: str) -> dict:
        ticket = self._get_obj(ticket_id)
        ticket.assigned_agent = agent
        ticket.updated_at = _now()
        self._log(ticket, "Assigned", agent)
        return ticket.to_dict()

    def add_tag(self, ticket_id: str, tag: str) -> dict:
        ticket = self._get_obj(ticket_id)
        tag = tag.strip()
        if tag and tag not in ticket.tags:
            ticket.tags.append(tag)
            ticket.updated_at = _now()
        return ticket.to_dict()

    def remove_tag(self, ticket_id: str, tag: str) -> dict:
        ticket = self._get_obj(ticket_id)
        if tag in ticket.tags:
            ticket.tags.remove(tag)
            ticket.updated_at = _now()
        return ticket.to_dict()

    def toggle_favorite(self, ticket_id: str) -> dict:
        ticket = self._get_obj(ticket_id)
        ticket.favorite = not ticket.favorite
        return ticket.to_dict()

    def add_note(self, ticket_id: str, author: str, text: str) -> dict:
        ticket = self._get_obj(ticket_id)
        ticket.notes.append(Note(timestamp=_now(), author=author or "Agent", text=text).to_dict())
        ticket.updated_at = _now()
        return ticket.to_dict()

    def escalate(self, ticket_id: str, reason: str | None = None) -> dict:
        ticket = self._get_obj(ticket_id)
        idx = PRIORITIES.index(ticket.priority) if ticket.priority in PRIORITIES else 1
        ticket.priority = PRIORITIES[min(idx + 1, len(PRIORITIES) - 1)]
        ticket.escalated = True
        ticket.escalation_reason = reason
        ticket.updated_at = _now()
        self._log(ticket, "Escalated", reason or f"Priority raised to {ticket.priority}")
        return ticket.to_dict()

    def resolve(self, ticket_id: str) -> dict:
        ticket = self._get_obj(ticket_id)
        ticket.status = RESOLVED_STATUS
        ticket.updated_at = _now()
        self._log(ticket, "Resolved")
        return ticket.to_dict()

    def reopen(self, ticket_id: str) -> dict:
        ticket = self._get_obj(ticket_id)
        ticket.status = OPEN_STATUS
        ticket.updated_at = _now()
        self._log(ticket, "Reopened")
        return ticket.to_dict()

    # -- delete ------------------------------------------------------------
    def delete(self, ticket_id: str) -> dict:
        ticket = self._tickets.pop(ticket_id.upper(), None)
        if not ticket:
            raise TicketNotFound(ticket_id)
        return ticket.to_dict()

    # -- dashboard metrics -----------------------------------------------
    def stats(self) -> dict:
        tickets = list(self._tickets.values())
        today = _now_dt().date()
        resolved_today = [
            t for t in tickets
            if t.status == RESOLVED_STATUS and datetime.fromisoformat(t.updated_at).date() == today
        ]
        resolution_times = [t.resolution_seconds() for t in tickets if t.resolution_seconds() is not None]
        avg_seconds = sum(resolution_times) / len(resolution_times) if resolution_times else None

        return {
            "total": len(tickets),
            "open": sum(1 for t in tickets if t.status == "Open"),
            "in_progress": sum(1 for t in tickets if t.status == "In Progress"),
            "resolved": sum(1 for t in tickets if t.status == RESOLVED_STATUS),
            "closed": sum(1 for t in tickets if t.status == "Closed"),
            "escalated": sum(1 for t in tickets if t.escalated),
            "high_priority": sum(1 for t in tickets if t.priority == "High"),
            "resolved_today": len(resolved_today),
            "avg_resolution_seconds": avg_seconds,
        }

    def all_categories(self) -> list[str]:
        cats = sorted({t.category for t in self._tickets.values()})
        return cats or DEFAULT_CATEGORIES

    def all_agents(self) -> list[str]:
        return sorted({t.assigned_agent for t in self._tickets.values() if t.assigned_agent})

    def all_tags(self) -> list[str]:
        tags = set()
        for t in self._tickets.values():
            tags.update(t.tags)
        return sorted(tags)
