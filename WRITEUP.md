# Focus & Next Steps

**What I focused on:** moving from a hand-rolled prototype to a stack built
on the tools a real support-AI team would actually use — LangGraph for
orchestration, LangChain for retrieval/tool abstractions, Pinecone for the
vector store — while keeping every external dependency swappable and, more
importantly, *provably working* in an environment with no Pinecone account
and no LLM API keys provisioned. Concretely: `rag/vector_store.py` builds a
real Pinecone-backed `VectorStore` when `PINECONE_API_KEY` is set and
transparently falls back to LangChain's in-memory store otherwise, with
identical interfaces on both sides, so nothing downstream (the retriever,
the graph) branches on which one is active. `llm.py` does the same for
generation: Ollama (open-source, local) first, hosted APIs only as
optional extras, deterministic extractive fallback last. The whole agent
is a compiled `StateGraph` with one node per ticket operation plus a RAG
node, routed by a regex classifier and checkpointed per `thread_id` — so
conversation state (last topic, last ticket) is a first-class part of the
graph rather than instance attributes on a Python object, and I verified
two concurrent threads never leak ticket context into each other.

The most recent pass fixed a real gap: earlier versions indexed each KB
entry whole (one vector per FAQ), which is a lookup table, not RAG. I
rewrote the 13 entries as full ~300-word support articles and added
`rag/chunking.py` (LangChain's `RecursiveCharacterTextSplitter`, ~1100
chars with 150 overlap) so the KB is now 30 indexed chunks/passages, with
chunk-level hits collapsed back to unique source articles for citation.
This surfaced a genuine bug worth mentioning on its own: BM25's IDF
weighting on a small corpus is easily skewed by one coincidental exact
token match, and a query for "this SSO issue" was losing to an unrelated
chunk purely because the relevant chunk's title says "SSO Login Issues"
(plural) — unstemmed BM25 treats "issue" and "issues" as unrelated tokens.
Adding stemming (`nltk.PorterStemmer`) to the BM25 tokenizer fixed it
without leaning on the semantic score to paper over a lexical miss.

One real engineering decision worth flagging for discussion: I didn't use
`langchain.retrievers.EnsembleRetriever` for the BM25+semantic fusion. This
project runs current LangChain (1.x), and `EnsembleRetriever` lived in the
legacy 0.3.x package — pinning back a major version to get one convenience
class would drag every other dependency down with it. Instead
`rag/hybrid_retriever.py` implements the same Reciprocal Rank Fusion
algorithm as a proper `BaseRetriever` subclass (LangChain's documented
extension point for custom retrieval strategies), and it additionally
exposes per-method scores in `Document.metadata` that `EnsembleRetriever`
never surfaced but that the confidence/citation-noise filtering genuinely
needs.

**What I'd improve with one more hour:** swap `TicketStore`'s in-memory
dict for SQLite/Postgres (the method signatures — create/get/list/update/
escalate/resolve/reopen/delete — are already storage-agnostic, so this is
one file); add LangSmith tracing, which is a couple of env vars given this
stack, for real observability into per-node latency and retrieval quality
in production; build a small labeled eval set to regression-test retrieval
precision and citation accuracy whenever the KB or RRF weighting changes,
rather than spot-checking examples by hand; and offer LLM-driven tool
selection (`llm.bind_tools(...)` + LangGraph's prebuilt `ToolNode`) as an
alternate router for teams that specifically want the model choosing
between ticket operations instead of the current deterministic regex
classifier.
