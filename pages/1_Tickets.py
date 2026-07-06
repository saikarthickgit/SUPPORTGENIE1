"""All tickets — 
search, 
filter,
sort, 
favorite, 
open for detail."""


import sys
from pathlib import Path
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from ui.components import ticket_row  
from ui.state import get_agent, get_selected_ticket  
from ui.theme import inject_theme  
st.set_page_config(page_title="Tickets — SupportGenie", page_icon="🎫", layout="wide")
inject_theme()

agent = get_agent()
store = agent.ticket_store

st.markdown('<div class="page-title">Tickets</div>', unsafe_allow_html=True)
st.markdown('<div class="page-sub">Every ticket, searchable, filterable, and sortable.</div>', unsafe_allow_html=True)

search_col, sort_col = st.columns([3, 1])
with search_col:
    search = st.text_input(
        "Search",
        placeholder="Search by ID, title, subject, description, customer, category, or tag...",
        label_visibility="collapsed",
    )
with sort_col:
    sort_by = st.selectbox(
        "Sort",
        options=["newest", "oldest", "priority", "status"],
        format_func=lambda v: {"newest": "Newest first", "oldest": "Oldest first", "priority": "Priority", "status": "Status"}[v],
        label_visibility="collapsed",
    )

with st.expander("Filters", expanded=False):
    f1, f2, f3, f4, f5 = st.columns(5)
    priority_f = f1.selectbox("Priority", ["All"] + ["High", "Medium", "Low"])
    status_f = f2.selectbox("Status", ["All", "Open", "In Progress", "Resolved", "Closed"])
    category_f = f3.selectbox("Category", ["All"] + store.all_categories())
    escalated_f = f4.selectbox("Escalated", ["All", "Yes", "No"])
    agents = store.all_agents()
    agent_f = f5.selectbox("Assigned Agent", ["All"] + agents) if agents else "All"
    favorites_only = st.checkbox("⭐ Favorites only")

tickets = store.list(
    status=None if status_f == "All" else status_f,
    priority=None if priority_f == "All" else priority_f,
    category=None if category_f == "All" else category_f,
    escalated=None if escalated_f == "All" else (escalated_f == "Yes"),
    assigned_agent=None if agent_f == "All" else agent_f,
    search=search or None,
    favorites_only=favorites_only,
    sort_by=sort_by,
)

st.caption(f"{len(tickets)} ticket(s)")
selected = get_selected_ticket()

with st.container(height=620):
    if not tickets:
        st.info("No tickets match your search/filters.")
    for t in tickets:
        action = ticket_row(t, selected=(t["ticket_id"] == selected), key_prefix="list_")
        if action == "favorite":
            store.toggle_favorite(t["ticket_id"])
            st.rerun()
        elif action == "open":
            st.session_state["selected_ticket_id"] = t["ticket_id"]
            st.switch_page("pages/3_Ticket_Detail.py")
