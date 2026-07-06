"""Export — download tickets as CSV, JSON, or PDF."""
import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from ui.export import to_csv_bytes, to_json_bytes, to_pdf_bytes  # noqa: E402
from ui.state import get_agent  # noqa: E402
from ui.theme import inject_theme  # noqa: E402

st.set_page_config(page_title="Export — SupportGenie", page_icon="📤", layout="wide")
inject_theme()

agent = get_agent()
store = agent.ticket_store

st.markdown('<div class="page-title">Export</div>', unsafe_allow_html=True)
st.markdown('<div class="page-sub">Export the entire ticket database, a filtered subset, or a single ticket.</div>', unsafe_allow_html=True)

scope = st.radio("Scope", ["Entire database", "Filtered tickets", "Single ticket"], horizontal=True)

tickets = []
label = "tickets"

if scope == "Entire database":
    tickets = store.list()
    label = "all_tickets"

elif scope == "Filtered tickets":
    f1, f2, f3 = st.columns(3)
    priority_f = f1.selectbox("Priority", ["All", "High", "Medium", "Low"])
    status_f = f2.selectbox("Status", ["All", "Open", "In Progress", "Resolved", "Closed"])
    escalated_f = f3.selectbox("Escalated", ["All", "Yes", "No"])
    tickets = store.list(
        priority=None if priority_f == "All" else priority_f,
        status=None if status_f == "All" else status_f,
        escalated=None if escalated_f == "All" else (escalated_f == "Yes"),
    )
    label = "filtered_tickets"

else:
    all_tickets = store.list()
    if not all_tickets:
        st.info("No tickets exist yet.")
        st.stop()
    options = [t["ticket_id"] for t in all_tickets]
    picked = st.selectbox("Ticket", options)
    tickets = [store.get(picked)]
    label = picked

st.caption(f"{len(tickets)} ticket(s) ready to export.")

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
c1, c2, c3 = st.columns(3)
with c1:
    st.download_button(
        "⬇ Download CSV",
        data=to_csv_bytes(tickets),
        file_name=f"{label}_{timestamp}.csv",
        mime="text/csv",
        use_container_width=True,
        disabled=not tickets,
    )
with c2:
    st.download_button(
        "⬇ Download JSON",
        data=to_json_bytes(tickets),
        file_name=f"{label}_{timestamp}.json",
        mime="application/json",
        use_container_width=True,
        disabled=not tickets,
    )
with c3:
    st.download_button(
        "⬇ Download PDF",
        data=to_pdf_bytes(tickets, title=f"SupportGenie Export — {label}") if tickets else b"",
        file_name=f"{label}_{timestamp}.pdf",
        mime="application/pdf",
        use_container_width=True,
        disabled=not tickets,
    )

if tickets:
    st.divider()
    st.dataframe(
        tickets,
        use_container_width=True,
        hide_index=True,
        column_order=["ticket_id", "title", "priority", "status", "category", "assigned_agent", "escalated", "created_at"],
    )
