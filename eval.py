"""
Evaluation script: compares your hybrid retrieval (BM25 + vector + cross-encoder
rerank, via retrieval.py) against a plain vector-only baseline, on a small
labeled Q&A set.

Metrics:
- Hit Rate: did the correct info appear anywhere in the top-k retrieved chunks?
- MRR (Mean Reciprocal Rank): how high up was the first relevant chunk?
  (rank 1 -> 1.0, rank 2 -> 0.5, rank 3 -> 0.33, not found -> 0.0)
- Refusal accuracy: for questions the document doesn't cover, did the mode
  correctly retrieve nothing confident enough to answer with?
- Latency: retrieval time for each mode, timed independently in this script
  (doesn't require any changes to retrieval.py).

This uses simple keyword matching against retrieved chunk text rather than an
LLM judge or hand-labeled chunk IDs — transparent, free, and good enough to
back up "hybrid retrieval measurably beats vector-only" with real numbers.

IMPORTANT: edit eval_dataset.json to match whatever document(s) you've actually
ingested. The shipped questions are written for "A Brief Introduction to AI.pdf" —
if you've ingested something else, these will all miss and the numbers will be
meaningless. Swap in your own document's Q&A pairs before reporting these numbers
anywhere (resume, interview, README).

Run: python eval.py
"""

import json
import statistics
import time

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

import config
import retrieval


def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=config.CHROMA_DIR,
    )


def load_eval_set(path: str = "eval_dataset.json"):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def chunk_contains_any_keyword(text: str, keywords: list[str]) -> bool:
    text_lower = text.lower()
    return any(kw.lower() in text_lower for kw in keywords)


def vector_only_retrieve(vectorstore, query: str):
    """Independent baseline: plain vector similarity search, no BM25, no rerank.
    Doesn't touch retrieval.py — just uses Chroma directly."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": config.TOP_K})
    return retriever.invoke(query)


def score_retrieval(docs, item: dict) -> dict:
    if item.get("should_refuse"):
        # correct behavior for an out-of-scope question is retrieving nothing
        correct = len(docs) == 0
        return {"hit": correct, "reciprocal_rank": 1.0 if correct else 0.0}

    keywords = item.get("expected_keywords", [])
    for rank, doc in enumerate(docs, start=1):
        if chunk_contains_any_keyword(doc.page_content, keywords):
            return {"hit": True, "reciprocal_rank": 1.0 / rank}
    return {"hit": False, "reciprocal_rank": 0.0}


def run_eval(vectorstore, eval_set, mode: str):
    """mode: 'vector' or 'hybrid'"""
    results = []
    for item in eval_set:
        t0 = time.perf_counter()
        if mode == "vector":
            docs = vector_only_retrieve(vectorstore, item["question"])
        else:
            docs = retrieval.retrieve(vectorstore, item["question"])
        elapsed = round(time.perf_counter() - t0, 3)

        score = score_retrieval(docs, item)
        score["timing_s"] = elapsed
        results.append(score)

    hit_rate = sum(r["hit"] for r in results) / len(results)
    mrr = statistics.mean(r["reciprocal_rank"] for r in results)
    avg_time = statistics.mean(r["timing_s"] for r in results)

    label = "VECTOR-ONLY (baseline)" if mode == "vector" else "HYBRID (BM25 + vector + rerank)"
    print(f"\n=== {label} ===")
    for item, r in zip(eval_set, results):
        status = "HIT " if r["hit"] else "MISS"
        print(f"  [{status}] {item['question']}  (RR={r['reciprocal_rank']:.2f}, {r['timing_s']}s)")
    print(f"  Hit Rate: {hit_rate:.0%}")
    print(f"  MRR:      {mrr:.3f}")
    print(f"  Avg time: {avg_time:.3f}s")

    return {"hit_rate": hit_rate, "mrr": mrr, "avg_time": avg_time}


def main():
    vectorstore = load_vectorstore()
    eval_set = load_eval_set()

    print("Warming up models (loading embeddings + cross-encoder into memory)...")
    retrieval.get_reranker()  # force the cross-encoder to load now, not mid-eval
    warmup_docs = vector_only_retrieve(vectorstore, eval_set[0]["question"])
    if warmup_docs:
        retrieval.rerank(eval_set[0]["question"], warmup_docs)  # warm up cross-encoder inference too

    print(f"\nRunning eval on {len(eval_set)} questions...")

    vector_only = run_eval(vectorstore, eval_set, mode="vector")
    hybrid = run_eval(vectorstore, eval_set, mode="hybrid")

    print("\n=== COMPARISON ===")
    print(f"Hit Rate:  vector-only {vector_only['hit_rate']:.0%}  ->  hybrid {hybrid['hit_rate']:.0%}")
    print(f"MRR:       vector-only {vector_only['mrr']:.3f}  ->  hybrid {hybrid['mrr']:.3f}")
    print(f"Avg time:  vector-only {vector_only['avg_time']:.3f}s  ->  hybrid {hybrid['avg_time']:.3f}s")

    latency_overhead = hybrid["avg_time"] - vector_only["avg_time"]
    hit_rate_delta = (hybrid["hit_rate"] - vector_only["hit_rate"]) * 100
    mrr_delta = hybrid["mrr"] - vector_only["mrr"]
    print(f"\nHybrid adds {latency_overhead:.3f}s avg latency per query for "
          f"{hit_rate_delta:+.0f}pp hit rate and {mrr_delta:+.3f} MRR change.")


if __name__ == "__main__":
    main()