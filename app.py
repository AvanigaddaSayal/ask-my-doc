"""
Streamlit UI for the LangChain RAG pipeline.
Upload docs -> ingest -> ask questions -> see answer + sources.

Run: streamlit run app.py
"""

import os
import re
import shutil
import streamlit as st

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import config
import retrieval

st.set_page_config(page_title="RAG Chat", page_icon="📄", layout="wide")

DATA_DIR = "./data"
os.makedirs(DATA_DIR, exist_ok=True)

PROMPT_TEMPLATE = """You are a helpful assistant answering questions using ONLY the context below.

STRICT RULE: If the context does not directly and explicitly answer the question, respond with
exactly: "This isn't covered in the document." Do NOT infer, guess, or construct an answer by
connecting loosely related concepts from the context. Partial relevance is not enough — only
answer if the context actually addresses the question.

Answer in your own words. Do NOT copy sentences verbatim from the context — paraphrase and synthesize instead.

The context below contains exactly {num_chunks} chunk(s), numbered [chunk 1] through [chunk {num_chunks}].
You may ONLY cite chunk numbers that actually appear in the context below. Never cite a chunk
number higher than {num_chunks} — it does not exist.

Context:
{context}

Question: {question}

If you do answer, cite which chunk(s) you used from the ones shown above. Do not include direct quotes.
"""


# ---------- Cached resources ----------
@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)


@st.cache_resource
def get_llm():
    return ChatGroq(
        model=config.LLM_MODEL,
        temperature=config.LLM_TEMPERATURE,
        api_key=config.GROQ_API_KEY,
    )


def get_vectorstore():
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=config.CHROMA_DIR,
    )


def format_docs(docs):
    formatted = []
    for i, d in enumerate(docs, start=1):
        source = os.path.basename(d.metadata.get("source", "unknown"))
        page = d.metadata.get("page", "")
        formatted.append(f"[chunk {i}] (source: {source}, page: {page})\n{d.page_content}")
    return "\n\n".join(formatted)


def sanitize_citations(answer: str, num_chunks: int) -> str:
    """The LLM sometimes cites a chunk number that doesn't exist in the context
    it was actually given (a form of hallucination at the citation level, not
    the content level). Rather than trust the prompt instruction alone, verify
    it: strip any [chunk N] reference where N is out of the valid 1..num_chunks
    range instead of showing the user a citation that points nowhere."""
    def replace_invalid(match):
        n = int(match.group(1))
        if 1 <= n <= num_chunks:
            return match.group(0)  # valid, keep as-is
        return ""  # invalid, strip it

    cleaned = re.sub(r"\[chunk (\d+)\]", replace_invalid, answer)
    # collapse any double spaces left behind by a stripped citation
    return re.sub(r"  +", " ", cleaned).strip()


def build_chain():
    llm = get_llm()
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    return prompt | llm | StrOutputParser()


def answer_question(vectorstore, question: str):
    """Hybrid retrieve (BM25 + vector) -> cross-encoder rerank+filter -> generate."""
    docs = retrieval.retrieve(vectorstore, question)
    if not docs:
        return "This isn't covered in the document.", []

    context = format_docs(docs)
    chain = build_chain()
    answer = chain.invoke({"context": context, "question": question, "num_chunks": len(docs)})
    answer = sanitize_citations(answer, len(docs))
    return answer, docs


def ingest_files(uploaded_files):
    docs = []
    for uf in uploaded_files:
        path = os.path.join(DATA_DIR, uf.name)
        with open(path, "wb") as f:
            f.write(uf.getbuffer())

        if uf.name.lower().endswith(".pdf"):
            docs.extend(PyPDFLoader(path).load())
        elif uf.name.lower().endswith(".txt"):
            docs.extend(TextLoader(path, encoding="utf-8").load())

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        encoding_name="cl100k_base",
    )
    chunks = splitter.split_documents(docs)

    vectorstore = Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=config.CHROMA_DIR,
    )
    ids = retrieval.chunk_ids(chunks)  # sha256 of content -> re-ingesting same
    vectorstore.add_documents(documents=chunks, ids=ids)  # text upserts, no dupes
    retrieval.invalidate_bm25_cache()  # corpus changed, force BM25 rebuild on next query
    return len(docs), len(chunks)


# ---------- UI ----------
st.title("📄 RAG Chat")
st.caption("LangChain + Chroma + HuggingFace — hybrid BM25+vector retrieval, cross-encoder reranked.")

with st.sidebar:
    st.header("1. Upload documents")
    uploaded_files = st.file_uploader(
        "PDF or TXT files", type=["pdf", "txt"], accept_multiple_files=True
    )
    if st.button("Ingest", use_container_width=True, disabled=not uploaded_files):
        with st.spinner("Chunking, embedding, storing in Chroma..."):
            n_docs, n_chunks = ingest_files(uploaded_files)
        st.success(f"Ingested {n_docs} document(s) → {n_chunks} chunks.")

    st.divider()
    st.header("2. Reset")
    if st.button("Clear vector store", use_container_width=True):
        if os.path.exists(config.CHROMA_DIR):
            shutil.rmtree(config.CHROMA_DIR)
        retrieval.invalidate_bm25_cache()
        st.cache_resource.clear()
        st.success("Chroma DB wiped.")

    st.divider()
    st.caption(f"Chunk size: {config.CHUNK_SIZE} tokens | Overlap: {config.CHUNK_OVERLAP} | Top-k: {config.TOP_K}")

st.header("Ask a question")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for s in msg["sources"]:
                    st.markdown(f"**{s['label']}** — {s['source']} (page {s['page']})")
                    st.caption(s["preview"])

question = st.chat_input("Ask something about your documents...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    if not os.path.exists(config.CHROMA_DIR):
        answer = "No documents ingested yet — upload files in the sidebar first."
        sources = []
    else:
        vectorstore = get_vectorstore()
        with st.spinner("Retrieving (BM25 + vector), reranking, generating..."):
            answer, docs = answer_question(vectorstore, question)

        sources = [
            {
                "label": f"chunk {i}",
                "source": os.path.basename(d.metadata.get("source", "unknown")),
                "page": d.metadata.get("page", ""),
                "preview": d.page_content[:150].replace("\n", " ") + "...",
            }
            for i, d in enumerate(docs, start=1)
        ]

    with st.chat_message("assistant"):
        st.markdown(answer)
        if sources:
            with st.expander("Sources"):
                for s in sources:
                    st.markdown(f"**{s['label']}** — {s['source']} (page {s['page']})")
                    st.caption(s["preview"])

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})