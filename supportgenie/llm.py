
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
