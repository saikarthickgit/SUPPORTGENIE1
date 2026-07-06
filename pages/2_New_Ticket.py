"""New Ticket — full support-ticket creation form with validation and
duplicate detection.
"""
import re
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from supportgenie.ticketing.store import DEFAULT_CATEGORIES, DuplicateTicketId  # noqa: E402
from ui.state import get_agent, get_agent_name  # noqa: E402
from ui.theme import inject_theme, priority_badge_html, status_badge_html  # noqa: E402

st.set_page_config(page_title="New Ticket — SupportGenie", page_icon="➕", layout="wide")
inject_theme()

agent = get_agent()
store = agent.ticket_store

st.markdown('<div class="page-title">New Ticket</div>', unsafe_allow_html=True)
st.markdown('<div class="page-sub">Create a support ticket with full details.</div>', unsafe_allow_html=True)

if "new_ticket_id" not in st.session_state:
    st.session_state.new_ticket_id = store.suggest_ticket_id()

def _suggest_new_id():
    st.session_state.new_ticket_id = store.suggest_ticket_id()


col_id, col_suggest = st.columns([3, 1])
with col_id:
    ticket_id = st.text_input("Ticket ID *", key="new_ticket_id")
with col_suggest:
    st.write("")
    st.write("")
    st.button("Suggest next ID", use_container_width=True, on_click=_suggest_new_id)

if ticket_id and not store.is_id_available(ticket_id):
    st.error(f"Ticket ID `{ticket_id}` is already in use — choose another or click Suggest next ID.")

c1, c2 = st.columns(2)
title = c1.text_input("Title *", key="new_title")
subject = c2.text_input("Subject", key="new_subject", help="Defaults to Title if left blank.")
description = st.text_area("Description *", key="new_description", height=120)

c3, c4, c5 = st.columns(3)
priority = c3.selectbox("Priority *", ["Low", "Medium", "High"], index=1, key="new_priority")
status = c4.selectbox("Status *", ["Open", "In Progress", "Resolved", "Closed"], key="new_status")
category_options = sorted(set(DEFAULT_CATEGORIES) | set(store.all_categories()))
category = c5.selectbox("Category *", category_options, key="new_category")

c6, c7 = st.columns(2)
assigned_agent = c6.text_input("Assigned Agent", key="new_agent", value=get_agent_name())
customer_name = c7.text_input("Customer Name", key="new_customer_name")

c8, c9 = st.columns(2)
customer_email = c8.text_input("Customer Email", key="new_customer_email")
tags_raw = c9.text_input("Tags (comma-separated)", key="new_tags", placeholder="billing, login, mobile")

c10, c11 = st.columns([1, 3])
escalated = c10.checkbox("Escalated", key="new_escalated")
escalation_reason = c11.text_input("Escalation Reason", key="new_escalation_reason", disabled=not escalated)

st.write("")


def _validate() -> list[str]:
    errors = []
    if not ticket_id.strip():
        errors.append("Ticket ID cannot be empty.")
    elif not store.is_id_available(ticket_id):
        errors.append(f"Ticket ID '{ticket_id}' is already in use.")
    if not title.strip():
        errors.append("Title is required.")
    if not description.strip():
        errors.append("Description is required.")
    if customer_email and not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", customer_email):
        errors.append("Customer Email doesn't look like a valid email address.")
    if escalated and not escalation_reason.strip():
        errors.append("Escalation Reason is required when Escalated is checked.")
    return errors


def _create_ticket():
    tags = [t.strip() for t in tags_raw.split(",") if t.strip()]
    try:
        ticket = store.create(
            title=title.strip(),
            priority=priority,
            description=description.strip(),
            ticket_id=ticket_id.strip(),
            subject=subject.strip() or title.strip(),
            status=status,
            category=category,
            assigned_agent=assigned_agent.strip() or None,
            customer_name=customer_name.strip() or None,
            customer_email=customer_email.strip() or None,
            escalated=escalated,
            escalation_reason=escalation_reason.strip() or None,
            tags=tags,
        )
    except DuplicateTicketId:
        st.error(f"Ticket ID '{ticket_id}' was just taken by another ticket — pick a different one.")
        return
    st.session_state.pop("new_ticket_duplicates", None)
    for key in list(st.session_state.keys()):
        if key.startswith("new_"):
            del st.session_state[key]
    st.session_state["selected_ticket_id"] = ticket["ticket_id"]
    st.success(f"Ticket {ticket['ticket_id']} created.")
    st.session_state["just_created_ticket"] = ticket["ticket_id"]
    st.rerun()


if st.session_state.get("just_created_ticket"):
    tid = st.session_state.pop("just_created_ticket")
    st.success(f"✅ Ticket **{tid}** created.")
    if st.button(f"View {tid} →"):
        st.session_state["selected_ticket_id"] = tid
        st.switch_page("pages/3_Ticket_Detail.py")

create_clicked = st.button("Create Ticket", type="primary")

if create_clicked:
    errors = _validate()
    if errors:
        for e in errors:
            st.error(e)
    else:
        duplicates = store.find_similar(title, description)
        if duplicates:
            st.session_state["new_ticket_duplicates"] = duplicates
        else:
            _create_ticket()

duplicates = st.session_state.get("new_ticket_duplicates")
if duplicates:
    st.warning("This ticket appears similar to an existing one.")
    for dup in duplicates:
        with st.container(border=True):
            st.markdown(
                f"**{dup['ticket_id']}** — {dup['title']} "
                f"{priority_badge_html(dup['priority'])} {status_badge_html(dup['status'])} "
                f"&nbsp;·&nbsp;{int(dup['similarity']*100)}% similar",
                unsafe_allow_html=True,
            )
            dc1, dc2 = st.columns(2)
            if dc1.button("View Existing Ticket", key=f"view_dup_{dup['ticket_id']}"):
                st.session_state["selected_ticket_id"] = dup["ticket_id"]
                st.switch_page("pages/3_Ticket_Detail.py")
            if dc2.button("Create Anyway", key=f"create_anyway_{dup['ticket_id']}", type="primary"):
                st.session_state.pop("new_ticket_duplicates", None)
                _create_ticket()
