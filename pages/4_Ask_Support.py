"""Ask Support — natural-language chat: ask a support question (grounded
in the knowledge base, with a source citation) or manage a ticket
("open a ticket...", "escalate it", "resolve it", ...).
"""
import sys
import uuid
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

from ui.state import get_agent  # noqa: E402
from ui.theme import inject_theme, priority_badge_html, status_badge_html  # noqa: E402

st.set_page_config(page_title="Ask Support — SupportGenie", page_icon="💬", layout="wide")
inject_theme()

agent = get_agent()

if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []
if "chat_thread_id" not in st.session_state:
    st.session_state.chat_thread_id = str(uuid.uuid4())

st.markdown('<div class="page-title">Ask Support</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="page-sub">Ask a question for a knowledge-base-grounded answer, '
    'or manage a ticket in plain language.</div>',
    unsafe_allow_html=True,
)


def render_ticket_card(ticket: dict):
    st.markdown(
        f'**🎫 Ticket** · {priority_badge_html(ticket["priority"])} {status_badge_html(ticket["status"])}',
        unsafe_allow_html=True,
    )
    st.json(ticket)


def render_turn(turn: dict):
    st.markdown(turn["content"])
    if turn.get("citations"):
        st.caption("Knowledge Base Match: " + ", ".join(turn["citations"]))
    if turn.get("ticket"):
        render_ticket_card(turn["ticket"])
    if turn.get("tickets") is not None:
        if turn["tickets"]:
            st.dataframe(
                turn["tickets"],
                use_container_width=True,
                hide_index=True,
                column_order=["ticket_id", "title", "priority", "status", "escalated"],
            )
        else:
            st.caption("No tickets found.")


for msg in st.session_state.chat_messages:
    with st.chat_message(msg["role"], avatar="🎧" if msg["role"] == "assistant" else None):
        render_turn(msg)

prompt = st.chat_input("Ask a support question, or manage a ticket...")
if prompt:
    st.session_state.chat_messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    turn = agent.chat(prompt, thread_id=st.session_state.chat_thread_id)
    turn_dict = {
        "role": "assistant",
        "content": turn.content,
        "citations": turn.citations,
        "ticket": turn.ticket,
        "tickets": turn.tickets,
    }
    with st.chat_message("assistant", avatar="🎧"):
        render_turn(turn_dict)

    st.session_state.chat_messages.append(turn_dict)

with st.sidebar:
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.chat_messages = []
        st.session_state.chat_thread_id = str(uuid.uuid4())
        st.rerun()
    st.caption(
        "Try: reset password · pricing options · "
        "\"open a ticket for this SSO issue, priority high\" · "
        "\"escalate it\" · \"resolve it\" · \"list tickets\""
    )
