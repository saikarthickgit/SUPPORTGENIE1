"""Chat model resolution.

The only backend is a locally-running open-source model via **Ollama**
(`ChatOllama` — llama3.1, qwen2.5, mistral, etc., your choice via
`OLLAMA_MODEL`).

If Ollama isn't available, `None` is returned and the RAG node falls back
to a deterministic, extractive answer built directly from the retrieved
chunks (see `graph/nodes.py`). That keeps the graph itself simple: nodes
call `resolve_chat_model()` once and branch on whether they got a real
`BaseChatModel` back.
"""
from __future__ import annotations

import requests

from .config import settings


def _ollama_available() -> bool:
    try:
        r = requests.get(f"{settings.ollama_host}/api/tags", timeout=1.5)
        return r.status_code == 200
    except requests.RequestException:
        return False


def resolve_chat_model():
    """Returns a LangChain `BaseChatModel`, or `None` for the extractive fallback."""
    if _ollama_available():
        from langchain_ollama import ChatOllama

        return ChatOllama(model=settings.ollama_model, base_url=settings.ollama_host, temperature=0.2)

    return None


def describe_backend(model) -> str:
    if model is None:
        return "template (offline, no LLM)"
    return f"{model.__class__.__name__} ({getattr(model, 'model', getattr(model, 'model_name', '?'))})"
