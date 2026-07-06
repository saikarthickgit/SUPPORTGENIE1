"""LangGraph state schema.

Conversation history (`messages`) is accumulated via LangGraph's built-in
`add_messages` reducer. Everything else — the last KB topic discussed, the
last ticket referenced, the most recent citations/ticket payload — is
plain replace-on-write state. This entirely replaces the previous
prototype's approach of stashing `_last_topic_doc_id` / `_last_ticket_id`
as mutable attributes on a Python agent object: here that context is part
of the graph's own persisted state, checkpointed per `thread_id` by
LangGraph's checkpointer (see `build_graph.py`), which is what makes
multi-session / multi-user deployments (e.g. one thread per Streamlit
session, or per support-chat conversation) safe without any extra
bookkeeping in the app layer.
"""
from __future__ import annotations

from typing import Annotated, Optional, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    citations: list[str]
    ticket: Optional[dict]
    tickets: Optional[list[dict]]
    last_topic_doc_id: Optional[str]
    last_ticket_id: Optional[str]
