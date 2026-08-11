import os
from dotenv import load_dotenv

load_dotenv()

# --- API keys ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# --- Chunking ---
CHUNK_SIZE = 650        # tokens, sits in the 500-800 range you asked for
CHUNK_OVERLAP = 100     # tokens

# --- Embeddings ---
# Free, local, no API key needed. Runs on CPU fine for a resume-scale project.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# --- Vector store ---
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "rag_docs"

# --- Retrieval ---
TOP_K = 5                    # final chunks passed to the LLM after reranking
CANDIDATE_K = 15             # chunks pulled by hybrid retrieval BEFORE reranking
BM25_WEIGHT = 0.4            # keyword search weight in the ensemble
VECTOR_WEIGHT = 0.6          # semantic search weight in the ensemble

# --- Reranking ---
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MIN_RERANK_SCORE = 0.0   # cross-encoder logit threshold; below this, treat as "not found"
                          # ms-marco cross-encoders output roughly -10 to +10;
                          # 0.0 is a reasonable "actually relevant" cutoff, tune after testing

# --- LLM ---
LLM_MODEL = "llama-3.1-8b-instant"
LLM_TEMPERATURE = 0.2