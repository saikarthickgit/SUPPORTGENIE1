"""Centralized runtime configuration, all overridable via environment
variables (see `.env.example`). Kept as one place so `app.py`/`cli.py`/
`ingest.py` never read `os.environ` directly.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    # -- knowledge base ---------------------------------------------------
    kb_path: str = os.environ.get("KB_PATH", "data/kb_seed/support_kb.json")
    # Any .pdf/.docx/.txt/.md file dropped here is loaded, chunked, and
    # indexed alongside the seed KB at startup — see rag/loaders.py.
    uploads_dir: str = os.environ.get("UPLOADS_DIR", "data/uploads")

    # -- embeddings (shared by Pinecone and the in-memory fallback) -------
    embedding_model: str = os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    embedding_dim: int = int(os.environ.get("EMBEDDING_DIM", "384"))

    # -- Pinecone -----------------------------------------------------------
    pinecone_api_key: str | None = os.environ.get("PINECONE_API_KEY") or None
    pinecone_index_name: str = os.environ.get("PINECONE_INDEX_NAME", "supportgenie-kb")
    pinecone_cloud: str = os.environ.get("PINECONE_CLOUD", "aws")
    pinecone_region: str = os.environ.get("PINECONE_REGION", "us-east-1")

    # -- chunking -------------------------------------------------------------
    # Articles are split into overlapping chunks before embedding/indexing —
    # see rag/chunking.py. ~1100 chars (~180-220 words) puts 2-4 chunks per
    # article at this KB's article length, small enough that a retrieved
    # chunk is a focused passage rather than an entire multi-topic article,
    # with enough overlap that a sentence isn't orphaned at a chunk boundary.
    chunk_size: int = int(os.environ.get("CHUNK_SIZE", "1100"))
    chunk_overlap: int = int(os.environ.get("CHUNK_OVERLAP", "150"))

    # -- hybrid retrieval ----------------------------------------------------
    # k = number of *source documents* returned for citation (spec: top-3
    # snippets/sources per query). fetch_k = number of raw *chunks* pulled
    # from BM25/vector search before fusing + collapsing to unique sources —
    # kept higher than k since several chunks can (and should) come from the
    # same source article.
    retrieval_k: int = int(os.environ.get("RETRIEVAL_K", "3"))
    retrieval_fetch_k: int = int(os.environ.get("RETRIEVAL_FETCH_K", "12"))
    rrf_k: int = int(os.environ.get("RRF_K", "60"))

    # -- LLM backend (Ollama only) -------------------------------------------
    ollama_model: str = os.environ.get("OLLAMA_MODEL", "llama3.1")
    ollama_host: str = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

    # -- LangGraph -----------------------------------------------------------
    default_thread_id: str = os.environ.get("DEFAULT_THREAD_ID", "default")


settings = Settings()
