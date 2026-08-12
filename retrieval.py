"""
Retrieval layer: hybrid (BM25 + vector) search with cross-encoder reranking.
Also handles content-hash based dedup so re-ingesting the same file never
creates duplicate chunks in Chroma.
"""

import hashlib

from langchain_community.retrievers import BM25Retriever
try:
    # LangChain 1.x moved this into langchain-classic
    from langchain_classic.retrievers import EnsembleRetriever
except ImportError:
    # LangChain 0.3.x location
    from langchain.retrievers import EnsembleRetriever
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

import config

_reranker = None
_bm25_cache = {"retriever": None, "doc_count": None}  # cache BM25 index between queries


def get_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(config.RERANK_MODEL)
    return _reranker


def invalidate_bm25_cache():
    """Call this after ingesting new documents so the next query rebuilds the
    BM25 index against the updated corpus, instead of reusing a stale one."""
    _bm25_cache["retriever"] = None
    _bm25_cache["doc_count"] = None


def hash_content(text: str) -> str:
    """Deterministic id from chunk content, used so Chroma upserts instead
    of duplicating when the same file/chunk gets ingested twice."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def chunk_ids(chunks):
    return [hash_content(c.page_content) for c in chunks]


def load_all_documents(vectorstore) -> list[Document]:
    """Pull every stored chunk back out of Chroma so BM25 has the full corpus
    to index against (BM25 needs the whole document set, not just top-k)."""
    raw = vectorstore.get(include=["documents", "metadatas"])
    docs = []
    for text, meta in zip(raw["documents"], raw["metadatas"]):
        docs.append(Document(page_content=text, metadata=meta or {}))
    return docs


def build_hybrid_retriever(vectorstore):
    """Combines keyword search (BM25) with semantic search (vector) so exact
    terms and paraphrased meaning both get a fair shot at surfacing chunks.

    BM25 index is cached and only rebuilt when the document count changes
    (i.e. after ingestion) — previously this rebuilt from scratch on every
    single query, which was the biggest source of latency in hybrid mode."""
    current_count = vectorstore._collection.count()  # cheap check, no data pulled

    if _bm25_cache["retriever"] is None or _bm25_cache["doc_count"] != current_count:
        all_docs = load_all_documents(vectorstore)
        if not all_docs:
            return None
        bm25_retriever = BM25Retriever.from_documents(all_docs)
        bm25_retriever.k = config.CANDIDATE_K
        _bm25_cache["retriever"] = bm25_retriever
        _bm25_cache["doc_count"] = current_count

    vector_retriever = vectorstore.as_retriever(
        search_kwargs={"k": config.CANDIDATE_K}
    )

    return EnsembleRetriever(
        retrievers=[_bm25_cache["retriever"], vector_retriever],
        weights=[config.BM25_WEIGHT, config.VECTOR_WEIGHT],
    )


def rerank(query: str, docs: list[Document], top_k: int = None) -> list[Document]:
    """Cross-encoder scores each (query, chunk) pair directly — more accurate
    than embedding similarity alone. Chunks below MIN_RERANK_SCORE are dropped
    so a merely-related chunk can't be used to construct a soft, made-up answer."""
    if not docs:
        return []

    top_k = top_k or config.TOP_K
    model = get_reranker()

    pairs = [[query, d.page_content] for d in docs]
    scores = model.predict(pairs)

    scored = sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)

    seen = set()
    result = []
    for score, doc in scored:
        if score < config.MIN_RERANK_SCORE:
            continue  # not actually relevant, drop it rather than let the LLM guess
        key = hash_content(doc.page_content)
        if key in seen:
            continue
        seen.add(key)
        result.append(doc)
        if len(result) >= top_k:
            break

    return result


def retrieve(vectorstore, query: str) -> list[Document]:
    """Full pipeline: hybrid retrieve candidates -> cross-encoder rerank -> top_k."""
    hybrid = build_hybrid_retriever(vectorstore)
    if hybrid is None:
        return []
    candidates = hybrid.invoke(query)
    return rerank(query, candidates, top_k=config.TOP_K)