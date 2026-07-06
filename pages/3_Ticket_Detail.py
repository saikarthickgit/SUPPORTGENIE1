"""Ticket Detail — full record, activity timeline, internal notes, actions,
and a "Suggested Resolution" panel (knowledge-base matches for this
ticket's description).
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from supportgenie.ticketing.store import DEFAULT_CATEGORIES, TicketNotFound  # noqa: E402
from ui.components import activity_timeline, confidence_bar, field_card, notes_list  # noqa: E402
from ui.state import get_agent, get_agent_name, get_selected_ticket  # noqa: E402
from ui.theme import inject_theme, priority_badge_html, status_badge_html  # noqa: E402

st.set_page_config(page_title="Ticket Detail — SupportGenie", page_icon="📄", layout="wide")
inject_theme()

agent = get_agent()
store = agent.ticket_store

selected_id = get_selected_ticket()
all_tickets = store.list()

if not all_tickets:
    st.markdown('<div class="page-title">Ticket Detail</div>', unsafe_allow_html=True)
    st.info("No tickets exist yet. Create one from the New Ticket page.")
    st.stop()

options = [t["ticket_id"] for t in all_tickets]
if selected_id not in options:
    selected_id = options[0]

picked = st.selectbox(
    "Ticket",
    options,
    index=options.index(selected_id),
    format_func=lambda tid: f"{tid} — {next(t['title'] for t in all_tickets if t['ticket_id']==tid)}",
)
if picked != selected_id:
    st.session_state["selected_ticket_id"] = picked
    st.rerun()

try:
    ticket = store.get(picked)
except TicketNotFound:
    st.error("Ticket not found (it may have been deleted).")
    st.stop()

star = "⭐" if ticket["favorite"] else "☆"
header_col, star_col = st.columns([6, 1])
with header_col:
    st.markdown(
        f'<div class="page-title">{ticket["ticket_id"]} — {ticket["title"]}</div>'
        f'<div style="margin:6px 0 18px 0;">{priority_badge_html(ticket["priority"])} '
        f'{status_badge_html(ticket["status"])} '
        + (
            '<span class="badge" style="background:#EF444422;color:#EF4444;">ESCALATED</span>'
            if ticket["escalated"]
            else ""
        )
        + "</div>",
        unsafe_allow_html=True,
    )
with star_col:
    if st.button(star, help="Toggle favorite"):
        store.toggle_favorite(ticket["ticket_id"])
        st.rerun()

tab_details, tab_activity, tab_notes, tab_resolution = st.tabs(
    ["Details", "Activity Timeline", "Internal Notes", "Suggested Resolution"]
)

with tab_details:
    d1, d2 = st.columns(2)
    with d1:
        field_card("Subject", ticket["subject"])
        field_card("Description", ticket["description"])
        field_card("Category", ticket["category"])
        field_card("Tags", ", ".join(ticket["tags"]) or "—")
    with d2:
        field_card("Assigned Agent", ticket["assigned_agent"])
        field_card("Customer", f"{ticket['customer_name'] or '—'} ({ticket['customer_email'] or 'no email'})")
        field_card("Escalation Reason", ticket["escalation_reason"])
        field_card("Created / Updated", f"{ticket['created_at'][:16].replace('T',' ')}  →  {ticket['updated_at'][:16].replace('T',' ')}")

    st.divider()
    st.markdown("##### Actions")
    a1, a2, a3, a4 = st.columns(4)
    if a1.button("Escalate", use_container_width=True, disabled=ticket["priority"] == "High"):
        store.escalate(ticket["ticket_id"])
        st.rerun()
    if a2.button("Resolve", use_container_width=True, disabled=ticket["status"] == "Resolved"):
        store.resolve(ticket["ticket_id"])
        st.rerun()
    if a3.button("Reopen", use_container_width=True, disabled=ticket["status"] == "Open"):
        store.reopen(ticket["ticket_id"])
        st.rerun()
    if a4.button("Delete", use_container_width=True):
        st.session_state["confirm_delete"] = ticket["ticket_id"]

    if st.session_state.get("confirm_delete") == ticket["ticket_id"]:
        st.warning(f"Delete ticket {ticket['ticket_id']}? This can't be undone.")
        dc1, dc2 = st.columns(2)
        if dc1.button("Yes, delete", type="primary"):
            store.delete(ticket["ticket_id"])
            st.session_state.pop("confirm_delete", None)
            st.session_state.pop("selected_ticket_id", None)
            st.switch_page("pages/1_Tickets.py")
        if dc2.button("Cancel"):
            st.session_state.pop("confirm_delete", None)
            st.rerun()

    st.divider()
    st.markdown("##### Update")
    u1, u2, u3 = st.columns(3)
    new_status = u1.selectbox(
        "Status", ["Open", "In Progress", "Resolved", "Closed"],
        index=["Open", "In Progress", "Resolved", "Closed"].index(ticket["status"]),
        key="detail_status",
    )
    new_agent = u2.text_input("Assigned Agent", value=ticket["assigned_agent"] or "", key="detail_agent")
    new_tag = u3.text_input("Add tag", key="detail_new_tag", placeholder="e.g. billing")
    if st.button("Apply updates"):
        if new_status != ticket["status"]:
            store.update(ticket["ticket_id"], status=new_status)
        if new_agent != (ticket["assigned_agent"] or ""):
            store.assign(ticket["ticket_id"], new_agent)
        if new_tag.strip():
            store.add_tag(ticket["ticket_id"], new_tag.strip())
        st.rerun()

with tab_activity:
    activity_timeline(ticket["activity"])

with tab_notes:
    note_text = st.text_area("Add an internal note", key="note_text", height=90)
    if st.button("Add Note"):
        if note_text.strip():
            store.add_note(ticket["ticket_id"], get_agent_name(), note_text.strip())
            st.session_state.note_text = ""
            st.rerun()
        else:
            st.error("Note text can't be empty.")
    st.divider()
    notes_list(ticket["notes"])

with tab_resolution:
    query = f"{ticket['title']}. {ticket['description']}"
    matches = agent.search_kb(query, k=3)
    if not matches:
        st.caption("No knowledge base match found for this ticket.")
    for m in matches:
        with st.container(border=True):
            st.markdown(f"**{m['title']}**  ·  `{m['id']}`")
            st.caption(f"Confidence Score: {m['confidence']}%")
            confidence_bar(m["confidence"])
            with st.expander("Knowledge Base Match — details"):
                st.write(m["snippet"])
