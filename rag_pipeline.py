"""
Retrieval + generation pipeline.
Hybrid BM25 + vector retrieval, cross-encoder reranked, then fed to Groq's LLM.

Run: python rag_pipeline.py
"""

import re

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

import config
import retrieval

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


def load_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL)
    return Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=config.CHROMA_DIR,
    )


def format_docs(docs):
    """Number the chunks so the LLM (and user) can trace citations back to a source."""
    formatted = []
    for i, d in enumerate(docs, start=1):
        source = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", "")
        formatted.append(f"[chunk {i}] (source: {source}, page: {page})\n{d.page_content}")
    return "\n\n".join(formatted)


def sanitize_citations(answer: str, num_chunks: int) -> str:
    """Strip any [chunk N] citation where N is out of the valid 1..num_chunks
    range — the LLM can fabricate citation numbers even when told the range."""
    def replace_invalid(match):
        n = int(match.group(1))
        return match.group(0) if 1 <= n <= num_chunks else ""

    cleaned = re.sub(r"\[chunk (\d+)\]", replace_invalid, answer)
    return re.sub(r"  +", " ", cleaned).strip()


def build_llm_chain():
    llm = ChatGroq(
        model=config.LLM_MODEL,
        temperature=config.LLM_TEMPERATURE,
        api_key=config.GROQ_API_KEY,
    )
    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    return prompt | llm | StrOutputParser()


def ask(question: str):
    vectorstore = load_vectorstore()

    # hybrid retrieve (BM25 + vector) -> cross-encoder rerank -> top_k
    docs = retrieval.retrieve(vectorstore, question)

    if not docs:
        print("\nThis isn't covered in the document.")
        return None, []

    chain = build_llm_chain()
    answer = chain.invoke({"context": format_docs(docs), "question": question, "num_chunks": len(docs)})
    answer = sanitize_citations(answer, len(docs))

    print("\n=== ANSWER ===")
    print(answer)

    print("\n=== SOURCES USED (hybrid retrieval + reranked) ===")
    for i, d in enumerate(docs, start=1):
        source = d.metadata.get("source", "unknown")
        page = d.metadata.get("page", "")
        preview = d.page_content[:120].replace("\n", " ")
        print(f"[chunk {i}] {source} (page {page}) -> {preview}...")

    return answer, docs


if __name__ == "__main__":
    while True:
        q = input("\nAsk a question (or 'exit'): ").strip()
        if q.lower() in ("exit", "quit"):
            break
        ask(q)