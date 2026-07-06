
from __future__ import annotations

import json
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

from .config import settings


def load_kb(kb_path: str | Path) -> list[dict]:
    with open(kb_path, encoding="utf-8") as f:
        return json.load(f)


def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=settings.embedding_model)


class KnowledgeBase:
    """Embeds every KB article once at startup and answers `retrieve(query)`
    with the top-k most relevant articles, each tagged with a similarity
    score used for the "not in knowledge base" confidence check.
    """

    def __init__(self, articles: list[dict], embeddings=None):
        self.articles = articles
        self._by_id = {a["id"]: a for a in articles}
        embeddings = embeddings or get_embeddings()
        docs = [
            Document(page_content=f"{a['title']}. {a['content']}", metadata={"id": a["id"], "title": a["title"]})
            for a in articles
        ]
        self._store = InMemoryVectorStore(embedding=embeddings)
        self._store.add_documents(docs, ids=[a["id"] for a in articles])

    def retrieve(self, query: str, k: int | None = None) -> list[dict]:
        k = k or settings.retrieval_k
        hits = self._store.similarity_search_with_score(query, k=k)
        return [
            {
                "id": doc.metadata["id"],
                "title": doc.metadata["title"],
                "content": self._by_id[doc.metadata["id"]]["content"],
                "score": float(score),
            }
            for doc, score in hits
        ]

    def has_confident_match(self, hits: list[dict]) -> bool:
        return bool(hits) and hits[0]["score"] >= 0.3


def build_knowledge_base(kb_path: str | Path | None = None) -> KnowledgeBase:
    return KnowledgeBase(load_kb(kb_path or settings.kb_path))
