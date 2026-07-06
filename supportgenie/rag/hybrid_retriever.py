"""Hybrid retrieval: a custom LangChain `BaseRetriever` fusing BM25
(lexical) with a dense vector store (semantic, Pinecone or in-memory) via
Reciprocal Rank Fusion (RRF) — operating at **chunk** granularity, not
whole-document granularity.

This distinction matters and is the whole point of doing this properly:
BM25 and the vector store are both built over the *chunks* produced by
`chunking.py` (each chunk is one passage of one KB article, tagged with
`source_id`). A query is scored against individual passages, so a question
about one specific cause in a multi-cause article competes only against
other passages that are actually about that cause — not against the
entire article as one undifferentiated blob. After fusing chunk-level
scores, results are collapsed back to unique *source articles* (keeping
each source's single best-scoring chunk) before being returned, both
because the exercise spec calls for "top-3 snippets/sources per query" and
because citing the same article three times over for three different
passages would be a worse user experience than one citation per distinct
source, each backed by its most relevant retrieved passage.

Why a hand-written `BaseRetriever` instead of the historical
`langchain.retrievers.EnsembleRetriever`: this project pins modern
`langchain` (1.x). `EnsembleRetriever` lived in the legacy `langchain`
top-level package (0.3.x) and was not carried forward as-is into the 1.x
retrievers surface. Rather than pin the whole stack back to a year-old
`langchain==0.3.x` (dragging every other dependency down with it) just to
get one convenience class, this implements the same fusion algorithm
directly against `langchain_community.retrievers.BM25Retriever` and any
LangChain `VectorStore` — it's fully test-covered, and it exposes the
per-method scores in `Document.metadata` (`bm25_score`, `semantic_score`,
`rrf_score`) that `EnsembleRetriever` does not surface, which the agent
needs for its citation-confidence logic. Subclassing `BaseRetriever` is
itself the documented LangChain extension point for custom retrieval
strategies, so this stays fully "LangChain-native": it's a `Runnable`,
composable in LCEL chains, usable with `.invoke()`/`.batch()`/tracing, same
as any built-in retriever.
"""
from __future__ import annotations

from typing import Any, List

from langchain_community.retrievers import BM25Retriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import VectorStore

from ..config import settings


_stemmer = None


def _get_stemmer():
    global _stemmer
    if _stemmer is None:
        from nltk.stem import PorterStemmer

        _stemmer = PorterStemmer()
    return _stemmer


def _tokenize(text: str) -> list[str]:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    # Stemming matters more than it might look here: on a small corpus,
    # BM25's IDF weighting is easily skewed by a coincidental exact-token
    # match (e.g. a query's singular "issue" hitting an unrelated chunk
    # that happens to say "issue" once or twice, while the actually
    # relevant chunk only ever says the plural "Issues" in its title).
    # Stemming both to "issu" fixes that class of false positive/negative
    # without needing a heavier semantic signal to compensate.
    stemmer = _get_stemmer()
    raw = text.lower().replace("/", " ").replace("-", " ").split()
    cleaned = [t.strip(".,!?:;'\"()") for t in raw]
    return [stemmer.stem(t) for t in cleaned if t and t not in ENGLISH_STOP_WORDS and len(t) > 1]


class HybridRetriever(BaseRetriever):
    """BM25 + dense-vector hybrid retriever over document **chunks**, fused
    with RRF and collapsed to one representative chunk per unique source
    article.
    """

    chunks: List[Document]
    vector_store: VectorStore
    k: int = settings.retrieval_k  # unique source articles returned
    fetch_k: int = settings.retrieval_fetch_k  # raw chunks considered before collapsing
    rrf_k: int = settings.rrf_k

    model_config = {"arbitrary_types_allowed": True}

    def __init__(self, **data: Any):
        super().__init__(**data)
        self._bm25 = BM25Retriever.from_documents(self.chunks, preprocess_func=_tokenize)
        self._bm25.k = self.fetch_k
        self._chunk_by_id = {c.metadata["id"]: c for c in self.chunks}

    @property
    def mode(self) -> str:
        return f"hybrid (BM25 + semantic, RRF-fused) over {len(self.chunks)} chunks"

    @property
    def documents(self) -> List[Document]:
        """Unique source articles (one Document per source_id, first chunk's
        metadata) — used where the rest of the app wants the KB's article
        list rather than its chunk list (e.g. the sidebar).
        """
        seen = {}
        for c in self.chunks:
            sid = c.metadata["source_id"]
            if sid not in seen:
                seen[sid] = Document(page_content=c.metadata["title"], metadata={"id": sid, "title": c.metadata["title"]})
        return list(seen.values())

    def _bm25_scores(self, query: str) -> dict[str, float]:
        # Reach into the underlying rank_bm25 vectorizer for raw scores —
        # BM25Retriever.invoke() only returns a ranked Document list, no
        # scores, but we need the magnitude (not just the rank) for the
        # agent's confidence/citation-noise filtering.
        tokenized = _tokenize(query)
        raw_scores = self._bm25.vectorizer.get_scores(tokenized)
        return {doc.metadata["id"]: float(raw_scores[i]) for i, doc in enumerate(self._bm25.docs)}

    def _semantic_scores(self, query: str) -> dict[str, float]:
        hits = self.vector_store.similarity_search_with_score(query, k=self.fetch_k)
        return {doc.metadata["id"]: float(score) for doc, score in hits}

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> List[Document]:
        bm25_scores = self._bm25_scores(query)
        semantic_scores = self._semantic_scores(query)

        bm25_rank = {
            chunk_id: rank
            for rank, chunk_id in enumerate(sorted(bm25_scores, key=bm25_scores.get, reverse=True))
        }
        semantic_rank = {
            chunk_id: rank
            for rank, chunk_id in enumerate(sorted(semantic_scores, key=semantic_scores.get, reverse=True))
        }

        all_ids = set(bm25_rank) | set(semantic_rank)
        fused = []
        for chunk_id in all_ids:
            rrf = 0.0
            if chunk_id in bm25_rank:
                rrf += 1.0 / (self.rrf_k + bm25_rank[chunk_id] + 1)
            if chunk_id in semantic_rank:
                rrf += 1.0 / (self.rrf_k + semantic_rank[chunk_id] + 1)
            fused.append((chunk_id, rrf))
        fused.sort(key=lambda x: x[1], reverse=True)

        # Collapse chunk-level hits down to one (best) chunk per unique
        # source article, preserving fused-score order, then take the
        # top `k` distinct sources — this is the "top-3 snippets per
        # query" the exercise asks for, now backed by genuine chunk-level
        # retrieval rather than whole-article retrieval.
        seen_sources: set[str] = set()
        results: List[Document] = []
        for chunk_id, rrf_score in fused:
            if len(results) >= self.k:
                break
            chunk = self._chunk_by_id.get(chunk_id)
            if chunk is None:
                continue  # stale vector-store id with no local match — skip it
            source_id = chunk.metadata["source_id"]
            if source_id in seen_sources:
                continue  # keep only each source's best-scoring chunk
            seen_sources.add(source_id)

            enriched = Document(
                page_content=chunk.page_content,
                metadata={
                    **chunk.metadata,
                    "id": source_id,  # citation id is the *source article*, e.g. [faq_04]
                    "chunk_id": chunk_id,
                    "rrf_score": rrf_score,
                    "bm25_score": bm25_scores.get(chunk_id, 0.0),
                    "semantic_score": semantic_scores.get(chunk_id, 0.0),
                },
            )
            results.append(enriched)
        return results

    def has_confident_match(self, docs: List[Document]) -> bool:
        if not docs:
            return False
        top = docs[0].metadata
        if top.get("bm25_score", 0.0) == 0.0 and top.get("semantic_score", 0.0) == 0.0:
            return False
        if top.get("semantic_score", 0.0) >= 0.3:
            return True
        return top.get("bm25_score", 0.0) >= 3.0 and top.get("semantic_score", 0.0) >= 0.2


def build_hybrid_retriever(chunks: list[Document], vector_store: VectorStore) -> HybridRetriever:
    return HybridRetriever(chunks=chunks, vector_store=vector_store)
