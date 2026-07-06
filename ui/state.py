"""Shared session/resource state used by every page.

`get_agent()` is `st.cache_resource`-cached, which in Streamlit's
multi-page model means every page in `pages/` sees the *same* agent
instance (same `TicketStore`, same vector index) within one running
server process — there's exactly one backend, many views onto it.
"""
import sys
import uuid
from pathlib import Path

import streamlit as st

_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from supportgenie.agent import SupportGenieAgent  # noqa: E402

KB_PATH = _ROOT / "data" / "kb_seed" / "support_kb.json"


@st.cache_resource
def get_agent() -> SupportGenieAgent:
    return SupportGenieAgent(KB_PATH)


def get_thread_id() -> str:
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    return st.session_state.thread_id


def get_agent_name() -> str:
    """The support agent's display name, used as the author on internal
    notes and the 'assigned agent' suggestion. Session-scoped only (no
    auth system here) — set once via the sidebar.
    """
    return st.session_state.get("agent_name", "Support Agent")


def set_selected_ticket(ticket_id: str):
    st.session_state["selected_ticket_id"] = ticket_id


def get_selected_ticket() -> str | None:
    return st.session_state.get("selected_ticket_id")
