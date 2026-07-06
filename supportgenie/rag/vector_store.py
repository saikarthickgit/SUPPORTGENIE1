"""Vector store construction: Pinecone in production, in-memory in dev/CI.

`build_vector_store()` is the single seam between "real cloud deployment"
and "runs anywhere with zero cloud account". Both branches return a
LangChain `VectorStore` with the exact same interface
(`similarity_search_with_score`, `add_documents`), so nothing downstream
(the hybrid retriever, the graph nodes) needs to know or care which one is
active — it's a genuine drop-in swap, not two code paths bolted together.

Critically, both branches embed and index **chunks**, not whole articles
(see `chunking.py`) — each chunk gets its own vector, its own id
(`faq_04_chunk1`), and carries `source_id`/`chunk_index` metadata pointing
back to its parent article. This is what makes semantic search here behave
like real RAG rather than a document lookup table: a query matches the
specific passage that's relevant, not "the whole article that happens to
contain one relevant sentence among several unrelated ones."

Production (Pinecone): if `PINECONE_API_KEY` is set, connects to (or
creates, as a serverless index) a Pinecone index and upserts all chunks
with deterministic ids so re-running ingestion is idempotent — safe to
call on every app boot.

Fallback (in-memory): LangChain's `InMemoryVectorStore` does brute-force
cosine similarity in RAM over the same chunks. Zero infra, zero signup,
resets on process restart. This is what runs in this repo's automated
tests/CI and in this submission's environment (no Pinecone account was
provisioned for the exercise) — see README for how to point it at a real
Pinecone index.
"""
from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from ..config import settings


def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=settings.embedding_model)


def _build_pinecone_store(chunks: list[Document], embeddings) -> tuple[VectorStore, str] | None:
    if not settings.pinecone_api_key:
        return None
    try:
        from pinecone import Pinecone, ServerlessSpec
        from langchain_pinecone import PineconeVectorStore

        pc = Pinecone(api_key=settings.pinecone_api_key)
        existing = {idx["name"] for idx in pc.list_indexes()} #name= supporgenie-<hash> (the name of the index)
        if settings.pinecone_index_name not in existing:
            pc.create_index(
                name=settings.pinecone_index_name,
                dimension=settings.embedding_dim,
                metric="cosine",
                spec=ServerlessSpec(cloud=settings.pinecone_cloud, region=settings.pinecone_region),
            )
        index = pc.Index(settings.pinecone_index_name)
        store = PineconeVectorStore(index=index, embedding=embeddings)

        try:
            stats = index.describe_index_stats()
            if stats.get("total_vector_count", 0) > 0:
                index.delete(delete_all=True)
        except Exception as exc:
            print(f"[supportgenie] Pinecone delete_all skipped/failed ({exc!r}); proceeding to upsert anyway.")

        store.add_documents(chunks, ids=[c.metadata["id"] for c in chunks]) #each chunks becomes a vector in the index, with its id being the metadata id of the chunk

        return store, f"pinecone:{settings.pinecone_index_name} ({len(chunks)} chunks)"
    except Exception as exc:  # noqa: BLE001 - deliberately broad: any Pinecone
        # failure (bad key, network, quota) should degrade, not crash the app.
        detail = getattr(exc, "body", None) or str(exc) or repr(exc)
        print(f"[supportgenie] Pinecone unavailable ({detail}); falling back to in-memory vector store.")
        return None


def build_vector_store(chunks: list[Document], embeddings=None) -> tuple[VectorStore, str]:
    """Embeds and indexes `chunks` (see `chunking.chunk_articles`) — NOT
    whole articles. Returns (vector_store, human-readable backend label).
    """
    embeddings = embeddings or get_embeddings()

    pinecone_result = _build_pinecone_store(chunks, embeddings)
    if pinecone_result is not None:
        return pinecone_result

    from langchain_core.vectorstores import InMemoryVectorStore

    store = InMemoryVectorStore(embedding=embeddings)
    store.add_documents(chunks, ids=[c.metadata["id"] for c in chunks])
    return store, f"in-memory ({len(chunks)} chunks; set PINECONE_API_KEY to use Pinecone)"
