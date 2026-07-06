"""SupportGenie — Product Support AI Agent. Run with: streamlit run app.py"""
import streamlit as st

from supportgenie.agent import VALID_SEVERITIES, SupportGenieAgent
from supportgenie.tools import list_tickets, set_ticket_status

st.set_page_config(page_title="SupportGenie", page_icon="🎧", layout="centered")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', -apple-system, sans-serif !important; }
.stApp { background: #0E1015; }
.page-title { font-size: 1.7rem; font-weight: 800; color: #E7E9EE; margin-bottom: 2px; }
.page-sub { color: #8B90A0; font-size: 0.92rem; margin-bottom: 22px; }
.badge {
    display: inline-block; padding: 3px 10px; border-radius: 999px;
    font-size: 0.72rem; font-weight: 700; letter-spacing: 0.02em;
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

SEVERITY_COLORS = {"Critical": "#DC2626", "High": "#EF4444", "Medium": "#F97316", "Low": "#22C55E"}


@st.cache_resource
def get_agent() -> SupportGenieAgent:
    return SupportGenieAgent()


agent = get_agent()

st.markdown('<div class="page-title">🎧 SupportGenie</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="page-sub">Ask a support question, or say "create a ticket" to open one.</div>',
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "ticket_form_open" not in st.session_state:
    st.session_state.ticket_form_open = False


def render_turn(turn: dict):
    st.markdown(turn["content"])
    if turn.get("citations"):
        sources = ", ".join(f"[{c['id']}] {c['title']}" for c in turn["citations"])
        st.caption(f"Sources: {sources}")
    if turn.get("ticket"):
        ticket = turn["ticket"]
        color = SEVERITY_COLORS.get(ticket["severity"], "#8B90A0")
        st.markdown(
            f'**🎫 Ticket** · <span class="badge" style="background:{color}22;color:{color};">{ticket["severity"]}</span>',
            unsafe_allow_html=True,
        )
        st.json(ticket)


chat_tab, dashboard_tab = st.tabs(["💬 Chat", "📋 Ticket Dashboard"])

# Called at the top level (not inside the tab) so Streamlit auto-pins it to
# the bottom of the page — it renders inline instead if nested in a tab.
prompt = st.chat_input("Ask a question, or say 'create a ticket'...")

with chat_tab:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="🎧" if msg["role"] == "assistant" else None):
            render_turn(msg)

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        turn = agent.chat(prompt)
        turn_dict = {"role": "assistant", "content": turn.content, "citations": turn.citations, "ticket": turn.ticket}
        with st.chat_message("assistant", avatar="🎧"):
            render_turn(turn_dict)

        st.session_state.messages.append(turn_dict)
        if turn.needs_ticket_form:
            st.session_state.ticket_form_open = True

    if st.session_state.ticket_form_open:
        with st.chat_message("assistant", avatar="🎧"):
            st.markdown("Please enter the following details:")
            with st.form("ticket_form", clear_on_submit=True):
                title = st.text_input("Title")
                severity = st.selectbox("Severity", VALID_SEVERITIES, index=2)
                summary = st.text_area("Summary")
                submitted = st.form_submit_button("Create ticket")

            if submitted:
                if not title.strip() or not summary.strip():
                    st.warning("Please fill in both the title and summary.")
                else:
                    turn = agent.open_ticket(title.strip(), severity, summary.strip())
                    turn_dict = {
                        "role": "assistant",
                        "content": turn.content,
                        "citations": turn.citations,
                        "ticket": turn.ticket,
                    }
                    st.session_state.messages.append(turn_dict)
                    st.session_state.ticket_form_open = False
                    st.rerun()

with dashboard_tab:
    tickets = list_tickets()
    if not tickets:
        st.caption("No tickets yet — create one from the Chat tab.")
    else:
        st.caption(f"{len(tickets)} ticket(s)")
        for ticket in reversed(tickets):
            status = ticket.get("status", "Open")
            color = SEVERITY_COLORS.get(ticket["severity"], "#8B90A0")
            status_color = "#8B90A0" if status == "Closed" else "#22C55E"
            with st.container(border=True):
                info_col, action_col = st.columns([5, 1])
                with info_col:
                    st.markdown(
                        f'**{ticket["ticket_id"]}** · {ticket["title"]} · '
                        f'<span class="badge" style="background:{color}22;color:{color};">{ticket["severity"]}</span> '
                        f'<span class="badge" style="background:{status_color}22;color:{status_color};">{status}</span>',
                        unsafe_allow_html=True,
                    )
                    st.caption(ticket["summary"])
                with action_col:
                    if status == "Closed":
                        if st.button("Reopen", key=f"reopen_{ticket['ticket_id']}", use_container_width=True):
                            set_ticket_status(ticket["ticket_id"], "Open")
                            st.rerun()
                    elif st.button("Close", key=f"close_{ticket['ticket_id']}", use_container_width=True):
                        set_ticket_status(ticket["ticket_id"], "Closed")
                        st.rerun()

with st.sidebar:
    st.markdown("### SupportGenie")
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    st.caption("**Knowledge base**")
    for article in agent.kb.articles:
        st.caption(f"`{article['id']}` {article['title']}")
    st.divider()
    st.caption(
        "Try:\n"
        "- \"How do I reset my password if I lost my phone?\"\n"
        "- \"SSO not working for new employees\"\n"
        "- \"Create a ticket\" (I'll ask for title, severity, summary)\n"
        "- \"Close ticket T-1A2B3C\" / \"Reopen ticket T-1A2B3C\"\n"
        "- \"What are your pricing options?\""
    )

