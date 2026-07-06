"""Reusable rendering components shared across pages."""
from __future__ import annotations

import streamlit as st

from .theme import priority_badge_html, status_badge_html


def stat_card(col, icon: str, value, label: str):
    with col:
        st.markdown(
            f"""
            <div class="stat-card">
                <div class="stat-icon">{icon}</div>
                <div class="stat-value">{value}</div>
                <div class="stat-label">{label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    hours = seconds / 3600
    if hours < 1:
        return f"{int(seconds / 60)}m"
    if hours < 24:
        return f"{hours:.1f}h"
    return f"{hours / 24:.1f}d"


def ticket_row(ticket: dict, *, selected: bool = False, key_prefix: str = ""):
    """Renders one row in a ticket list: id/title/badges + a favorite star
    toggle + an "Open" button. Returns ("favorite" | "open" | None) —
    caller decides what to do (toggle favorite in the store, or navigate
    to the detail page) so this stays a pure render+signal component.
    """
    action = None
    css_class = "ticket-row selected" if selected else "ticket-row"
    star = "⭐" if ticket.get("favorite") else "☆"

    c1, c2, c3 = st.columns([0.5, 8, 1.3])
    with c1:
        if st.button(star, key=f"{key_prefix}fav_{ticket['ticket_id']}", help="Toggle favorite"):
            action = "favorite"
    with c2:
        st.markdown(
            f"""
            <div class="{css_class}">
                <span class="ticket-id">{ticket['ticket_id']}</span>
                &nbsp;·&nbsp;<span class="ticket-row-title">{ticket['title']}</span>
                &nbsp;{priority_badge_html(ticket['priority'])} {status_badge_html(ticket['status'])}
                {'&nbsp;<span class="badge" style="background:#EF444422;color:#EF4444;">ESCALATED</span>' if ticket.get('escalated') else ''}
                <div class="ticket-meta">{ticket.get('category','General')} · {ticket.get('assigned_agent') or 'Unassigned'} · {ticket['created_at'][:16].replace('T',' ')}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        if st.button("Open →", key=f"{key_prefix}open_{ticket['ticket_id']}", use_container_width=True):
            action = "open"
    return action


def activity_timeline(activity: list[dict]):
    if not activity:
        st.caption("No activity yet.")
        return
    for event in reversed(activity):
        st.markdown(
            f"""
            <div class="timeline-item">
                <div class="timeline-dot"></div>
                <div>
                    <div class="timeline-event">{event['event']}</div>
                    <div class="timeline-detail">{event.get('detail','')}</div>
                    <div class="timeline-time">{event['timestamp'].replace('T',' ')}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def notes_list(notes: list[dict]):
    if not notes:
        st.caption("No internal notes yet.")
        return
    for note in reversed(notes):
        st.markdown(
            f"""
            <div class="note-card">
                <span class="note-author">{note['author']}</span>
                <span class="note-time">&nbsp;·&nbsp;{note['timestamp'].replace('T',' ')}</span>
                <div class="note-text">{note['text']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def confidence_bar(pct: float):
    st.markdown(
        f"""
        <div class="confidence-track"><div class="confidence-fill" style="width:{pct}%;"></div></div>
        """,
        unsafe_allow_html=True,
    )


def field_card(label: str, value: str):
    st.markdown(
        f"""
        <div class="field-card">
            <div class="field-label">{label}</div>
            <div class="field-value">{value if value else '—'}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
