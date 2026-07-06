"""SupportGenie — Dashboard. Run with: streamlit run app.py"""

import sys
from pathlib import Path
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent)) # here the file is SupportGenie/app.py, so we add the parent directory to the path

from ui.components import stat_card, ticket_row, format_duration  
from ui.state import get_agent, get_agent_name  
from ui.theme import inject_theme  

st.set_page_config(page_title="SupportGenie — Dashboard", layout="wide")
inject_theme()

agent = get_agent()
store = agent.ticket_store

with st.sidebar:
    st.markdown("### SupportGenie")
    st.caption("Customer Support Platform")
    name = st.text_input("Your name", value=get_agent_name(), key="agent_name_input")
    st.session_state["agent_name"] = name or "Support Agent"
    st.divider()

st.markdown('<div class="page-title">Dashboard-SG</div>', unsafe_allow_html=True)
st.markdown('<div class="page-sub">Overview of current ticket volume and performance.</div>', unsafe_allow_html=True)

stats = store.stats()

#code for the 6 stat cards

row1 = st.columns(3)
stat_card(row1[0], "", stats["open"], "Open Tickets")
stat_card(row1[1], "", stats["closed"], "Closed Tickets")
stat_card(row1[2], "", stats["escalated"], "Escalated Tickets")

row2 = st.columns(3)
stat_card(row2[0], "", stats["high_priority"], "High Priority Tickets")
stat_card(row2[1], "", stats["resolved_today"], "Resolved Today")
stat_card(row2[2], "", format_duration(stats["avg_resolution_seconds"]), "Avg Resolution Time")

st.write("")
st.write("")

# code for the high priority tickets and favorite tickets sections

high_priority = store.high_priority()
st.markdown(
    f'<div class="page-title" style="font-size:1.25rem;">🔴 High Priority '
    f'<span class="badge" style="background:#EF444422;color:#EF4444;">{len(high_priority)}</span></div>',
    unsafe_allow_html=True,
)
if high_priority:
    for t in high_priority[:10]:
        action = ticket_row(t, key_prefix="hp_")
        if action == "favorite":
            store.toggle_favorite(t["ticket_id"])
            st.rerun()
        elif action == "open":
            st.session_state["selected_ticket_id"] = t["ticket_id"]
            st.switch_page("pages/3_Ticket_Detail.py")
else:
    st.caption("No high priority tickets right now.")

st.write("")
favorites = store.list(favorites_only=True)
st.markdown('<div class="page-title" style="font-size:1.25rem;">⭐ Favorite Tickets</div>', unsafe_allow_html=True)
if favorites:
    for t in favorites:
        action = ticket_row(t, key_prefix="fav_dash_")
        if action == "favorite":
            store.toggle_favorite(t["ticket_id"])
            st.rerun()
        elif action == "open":
            st.session_state["selected_ticket_id"] = t["ticket_id"]
            st.switch_page("pages/3_Ticket_Detail.py")
else:
    st.caption("No favorites yet — star a ticket from the Tickets page to pin it here.")
