
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    kb_path: str = os.environ.get("KB_PATH", "data/kb_seed/support_kb.json")
    tickets_path: str = os.environ.get("TICKETS_PATH", "data/tickets.json")

    # Open-source sentence embedding model (local, no API key required).
    embedding_model: str = os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    # Top-3 most relevant snippets per query, per spec.
    retrieval_k: int = int(os.environ.get("RETRIEVAL_K", "3"))

    # Open-source LLM served locally via Ollama.
    ollama_model: str = os.environ.get("OLLAMA_MODEL", "llama3.1")
    ollama_host: str = os.environ.get("OLLAMA_HOST", "http://localhost:11434")


settings = Settings()
