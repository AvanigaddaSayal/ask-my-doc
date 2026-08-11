# RAG Chat — Hybrid Retrieval with Cross-Encoder Reranking

A document Q&A system built with LangChain, ChromaDB, and Groq. Upload PDFs or
text files, ask questions, get answers grounded in the document — with source
citations and a refusal mechanism for questions the document doesn't cover.

![App demo — asking a question and viewing sources](screenshots/app_demo.png)

## Why this isn't just "vector search + LLM"

Naive RAG (plain vector similarity search feeding an LLM) has well-known failure
modes this project specifically addresses:

| Problem | Fix |
|---|---|
| Pure vector search misses exact keyword/term matches | Hybrid retrieval: BM25 (keyword) + vector (semantic) search combined |
| Fast retrieval methods are approximate and noisy | Cross-encoder reranking as a second, more precise scoring pass |
| Re-ingesting a document creates duplicate chunks | Content-hash (SHA-256) IDs — re-ingestion upserts instead of duplicating |
| LLMs hallucinate confident answers from weak context | Minimum relevance score threshold + strict prompt instructing refusal over guessing |
| Fixed-size chunking cuts context at boundaries | Token-aware chunking (650 tokens/chunk) with 100-token overlap |

## Architecture

1. **Chunking** — `RecursiveCharacterTextSplitter.from_tiktoken_encoder`, 650 tokens/chunk, 100-token overlap.
2. **Embeddings** — `sentence-transformers/all-MiniLM-L6-v2` (local, free, no API key required).
3. **Vector store** — ChromaDB, persisted to `./chroma_db`.
4. **Retrieval** — hybrid: `BM25Retriever` (keyword) + Chroma vector retriever, combined via `EnsembleRetriever` (weighted 0.4 / 0.6), pulling 15 candidates.
5. **Reranking** — `cross-encoder/ms-marco-MiniLM-L-6-v2` rescoring all 15 candidates directly against the query, keeping the top 5 above a minimum relevance threshold.
6. **Generation** — Groq-hosted `llama-3.1-8b-instant`, prompted to answer only from retrieved context, paraphrase rather than quote, cite chunk numbers, and explicitly refuse when the context doesn't cover the question.
7. **UI** — Streamlit: upload, ingest, chat, expandable source view per answer.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # then paste your own GROQ_API_KEY in
```

Get a free Groq API key at https://console.groq.com/keys.

## Usage

**Option A — Streamlit UI (recommended)**
```bash
streamlit run app.py
```
Upload PDF/TXT files in the sidebar, click Ingest, then ask questions in the chat box.

**Option B — CLI**
```bash
python ingest.py       # drop files in ./data first
python rag_pipeline.py # then ask questions interactively
```

## Evaluation

```bash
python eval.py
```
Compares hybrid retrieval (this project's actual pipeline) against a plain
vector-only baseline on the Q&A pairs in `eval_dataset.json`, reporting Hit Rate,
MRR, and latency for both — so retrieval quality claims are backed by numbers,
not assumed. **Edit `eval_dataset.json` to match whatever document you've
ingested** before trusting these numbers; the shipped questions are written for
the sample AI-intro PDF.

## Configuration

All tunables live in `config.py`: chunk size/overlap, embedding model, retrieval
weights and candidate count, rerank model and score threshold, LLM model/temperature.

## Known limitations

- Tested primarily on a single document; multi-document retrieval quality hasn't
  been benchmarked at scale.
- `MIN_RERANK_SCORE` threshold is a starting estimate, not empirically tuned —
  worth calibrating against your own documents before relying on the refusal behavior.
- `eval_dataset.json` is a small, handmade set (5 questions) tied to one sample
  PDF — good for demonstrating the evaluation methodology, not a rigorous benchmark.

## Stack

LangChain · ChromaDB · HuggingFace sentence-transformers · cross-encoder reranker ·
Groq (LLaMA 3.1 8B) · Streamlit
