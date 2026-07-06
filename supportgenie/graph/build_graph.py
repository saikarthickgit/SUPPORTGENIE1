"""Wires the LangGraph `StateGraph`: one node per intent, a single
conditional entry edge, and an in-memory checkpointer keyed by `thread_id`
so each conversation (one per Streamlit session / CLI run / support chat)
gets its own persisted state — last KB topic, last ticket referenced, full
message history — without any app-level session bookkeeping.

`MemorySaver` is the in-process checkpointer (fine for a demo / single
instance). For a real multi-instance deployment, swap it for
`langgraph.checkpoint.postgres.PostgresSaver` or `SqliteSaver` — same
`StateGraph.compile(checkpointer=...)` call site, nothing else changes.
"""
from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from . import nodes
from .state import AgentState

ROUTE_TO_NODE = {
    "answer_question": "answer_question",
    "create_ticket": "create_ticket",
    "escalate_ticket": "escalate_ticket",
    "resolve_ticket": "resolve_ticket",
    "reopen_ticket": "reopen_ticket",
    "delete_ticket": "delete_ticket",
    "list_tickets": "list_tickets",
    "get_ticket": "get_ticket",
}


def build_graph(retriever, chat_model, ticket_tools):
    graph = StateGraph(AgentState)

    graph.add_node("answer_question", nodes.make_rag_node(retriever, chat_model))
    graph.add_node("create_ticket", nodes.make_create_ticket_node(ticket_tools, retriever))
    graph.add_node("escalate_ticket", nodes.make_escalate_node(ticket_tools))
    graph.add_node("resolve_ticket", nodes.make_resolve_node(ticket_tools))
    graph.add_node("reopen_ticket", nodes.make_reopen_node(ticket_tools))
    graph.add_node("delete_ticket", nodes.make_delete_node(ticket_tools))
    graph.add_node("list_tickets", nodes.make_list_node(ticket_tools))
    graph.add_node("get_ticket", nodes.make_get_node(ticket_tools))

    graph.add_conditional_edges(START, nodes.route, ROUTE_TO_NODE)
    for node_name in ROUTE_TO_NODE.values():
        graph.add_edge(node_name, END)

    return graph.compile(checkpointer=MemorySaver())
