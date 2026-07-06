"""Document loading + chunking.

This is the piece that was missing from the earlier version of this
project: articles were being indexed whole, one vector per FAQ entry,
which is closer to a lookup table than to RAG. Real support articles run
to hundreds of words covering multiple sub-topics (symptoms, causes,
step-by-step fixes, edge cases) — indexing the whole thing as one chunk
means a query about one specific cause competes, at the embedding level,
against every other paragraph in that same article, and a citation always
points at the entire article rather than the specific passage that
actually answered the question.

`load_and_chunk_kb()` instead:
  1. loads each KB entry as one "source article" `Document`
     (`metadata.id`/`title` — used for the sidebar/citation display),
  2. splits each article into overlapping chunks via LangChain's
     `RecursiveCharacterTextSplitter`, which tries paragraph breaks first,
     then sentence breaks, then word breaks — so chunks land on natural
     boundaries instead of mid-sentence,
  3. returns the chunks as what actually gets embedded and indexed, each
     tagged with `source_id`/`title`/`chunk_index`/`chunk_id` so a chunk-level
     hit can be traced back to (and deduplicated against) its source
     article for citations.
"""
from __future__ import annotations
import json
from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ..config import settings


def load_kb_articles(kb_path: str | Path) -> list[Document]:
    """One Document per KB entry, full article text, unsplit."""
    with open(kb_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return [
        Document(
            page_content=f"{d['title']}. {d['content']}",
            metadata={"id": d["id"], "title": d["title"]},
        )
        for d in raw
    ]


def chunk_articles(
    articles: list[Document],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """Split each article into overlapping chunks, tagged for traceability
    back to its source article.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=chunk_overlap or settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[Document] = []
    for article in articles:
        source_id = article.metadata["id"]
        title = article.metadata["title"]
        pieces = splitter.split_text(article.page_content)
        for idx, piece in enumerate(pieces):
            chunks.append(
                Document(
                    page_content=piece,
                    metadata={
                        "id": f"{source_id}_chunk{idx}",
                        "source_id": source_id,
                        "title": title,
                        "chunk_index": idx,
                        "chunk_count": len(pieces),
                    },
                )
            )
    return chunks


def load_and_chunk_kb(
    kb_path: str | Path, uploads_dir: str | Path | None = None
) -> tuple[list[Document], list[Document]]:
    """Returns (articles, chunks) — articles for display/citation metadata,
    chunks for embedding/indexing/retrieval.

    If `uploads_dir` is given (or `settings.uploads_dir` exists), any
    supported file dropped there (see `loaders.py`) is loaded and merged in
    alongside the seed KB *before* chunking — so a user's own document goes
    through the identical chunk → embed → index → hybrid-retrieve pipeline
    as the built-in FAQ articles, and is citable the same way.
    """
    articles = load_kb_articles(kb_path)

    if uploads_dir is not None:
        from .loaders import load_uploads_dir

        articles = articles + load_uploads_dir(uploads_dir)

    chunks = chunk_articles(articles)
    return articles, chunks
