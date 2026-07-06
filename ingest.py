#!/usr/bin/env python3
"""Standalone ingestion pipeline: load the KB (+ any files in
data/uploads/), chunk it, and upsert it into the configured vector store
(Pinecone if `PINECONE_API_KEY` is set, otherwise the in-memory store).

Decoupling ingestion from the serving app (`app.py`/`cli.py`) is a
deliberate production pattern: in a real deployment you run this as a
one-off job / CI step whenever the KB or uploaded files change, so app
startup never pays an embedding/upsert cost or depends on write access to
the index. The app itself only ever *reads* from the vector store.

(The in-memory backend is the exception: it has nothing to persist between
processes, so `SupportGenieAgent` re-runs this same ingestion logic inline
at startup when Pinecone isn't configured — see
`rag/vector_store.build_vector_store`. Against a real Pinecone index, this
script is what you'd run instead.)

Usage:
    python3 ingest.py                       # data/kb_seed/support_kb.json + data/uploads/*
    python3 ingest.py --kb path/to/kb.json --uploads-dir path/to/dir
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from supportgenie.config import settings  # noqa: E402
from supportgenie.rag.chunking import load_and_chunk_kb  # noqa: E402
from supportgenie.rag.vector_store import build_vector_store, get_embeddings  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Ingest the SupportGenie KB into the vector store.")
    parser.add_argument("--kb", default=settings.kb_path, help="Path to the KB JSON file.")
    parser.add_argument(
        "--uploads-dir",
        default=settings.uploads_dir,
        help="Directory of extra .pdf/.docx/.txt/.md files to index alongside the KB.",
    )
    args = parser.parse_args()

    print(f"Loading KB from {args.kb} ...")
    print(f"Loading uploads from {args.uploads_dir} ...")
    articles, chunks = load_and_chunk_kb(args.kb, uploads_dir=args.uploads_dir)
    n_uploaded = sum(1 for a in articles if a.metadata.get("origin") == "upload")
    print(f"  {len(articles) - n_uploaded} seed KB articles + {n_uploaded} sections from uploads")
    print(f"  -> {len(chunks)} chunks after splitting")

    print(f"Embedding with {settings.embedding_model} ...")
    embeddings = get_embeddings()

    print("Building/connecting vector store ...")
    _, backend = build_vector_store(chunks, embeddings)
    print(f"Done. Backend: {backend}")

    if backend.startswith("in-memory"):
        print(
            "\nNote: the in-memory backend doesn't persist across processes, "
            "so this run's ingestion only proves the pipeline works — the "
            "app will re-ingest at its own startup. Set PINECONE_API_KEY to "
            "actually persist this into a real index."
        )


if __name__ == "__main__":
    main()
