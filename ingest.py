"""
Loads documents from ./data, splits into token-based chunks,
embeds them, and stores in a persistent ChromaDB collection.

Run: python ingest.py
"""

import os
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    DirectoryLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

import config
import retrieval


def load_documents(data_dir: str = "./data"):
    """Load every .pdf and .txt file under data_dir."""
    docs = []

    pdf_loader = DirectoryLoader(
        data_dir, glob="**/*.pdf", loader_cls=PyPDFLoader, show_progress=True
    )
    docs.extend(pdf_loader.load())

    txt_loader = DirectoryLoader(
        data_dir, glob="**/*.txt", loader_cls=TextLoader, show_progress=True
    )
    docs.extend(txt_loader.load())

    print(f"[ingest] loaded {len(docs)} raw documents from {data_dir}")
    return docs


def split_documents(docs):
    """Token-aware splitter: chunk_size=650 tokens, overlap=100 tokens."""
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        encoding_name="cl100k_base",  # same tokenizer family as most modern LLMs
    )
    chunks = splitter.split_documents(docs)
    print(f"[ingest] split into {len(chunks)} chunks "
          f"(~{config.CHUNK_SIZE} tokens, {config.CHUNK_OVERLAP} overlap)")
    return chunks


def build_vectorstore(chunks):
    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)

    vectorstore = Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=config.CHROMA_DIR,
    )
    ids = retrieval.chunk_ids(chunks)  # sha256(content) -> re-running ingest.py
    vectorstore.add_documents(documents=chunks, ids=ids)  # upserts, no dupes
    retrieval.invalidate_bm25_cache()  # corpus changed, force BM25 rebuild on next query
    print(f"[ingest] stored {len(chunks)} chunks in Chroma at {config.CHROMA_DIR}")
    return vectorstore


def main():
    if not os.path.isdir("./data") or not os.listdir("./data"):
        print("[ingest] put your PDFs/TXT files inside ./data first.")
        return

    docs = load_documents()
    chunks = split_documents(docs)
    build_vectorstore(chunks)
    print("[ingest] done.")


if __name__ == "__main__":
    main()