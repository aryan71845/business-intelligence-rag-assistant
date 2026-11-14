
import os
import sys

import faiss
import numpy as np
import streamlit as st
from sentence_transformers import SentenceTransformer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from llm_provider import generate


@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def load_rag_index():
    rag_dir = os.path.dirname(os.path.abspath(__file__))
    index_file = os.path.join(rag_dir, "faiss_index.bin")
    chunks_file = os.path.join(rag_dir, "chunks.npy")

    if not os.path.isfile(index_file) or not os.path.isfile(chunks_file):
        raise RuntimeError(
            "The document search index is missing. Build the RAG index before asking document questions."
        )

    try:
        index = faiss.read_index(index_file)
        chunks = np.load(chunks_file, allow_pickle=True).tolist()
    except (OSError, RuntimeError, ValueError) as exc:
        raise RuntimeError(
            "The document search index could not be loaded. Rebuild the RAG index."
        ) from exc

    if not isinstance(chunks, list) or not chunks or index.ntotal <= 0:
        raise RuntimeError(
            "The document search index is empty. Add documents and rebuild the RAG index."
        )

    if len(chunks) < index.ntotal:
        raise RuntimeError(
            "The document search index and its text chunks do not match. Rebuild the RAG index."
        )

    return index, chunks


def ask_rag(question, provider=None):

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Enter a question to search the documents.")

    model = load_model()
    index, chunks = load_rag_index()

    try:
        question_embedding = model.encode([question.strip()])
    except Exception as exc:
        raise RuntimeError(
            "Could not prepare the question for document search."
        ) from exc

    # Retrieve the top 3 relevant chunks
    top_k = min(3, index.ntotal)

    distances, indices = index.search(
        np.asarray(question_embedding, dtype="float32"),
        k=top_k
    )

    # Collect valid and unique chunks
    retrieved_chunks = []
    seen_indices = set()

    for chunk_index in indices[0]:

        chunk_index = int(chunk_index)

        if chunk_index < 0 or chunk_index >= len(chunks):
            continue

        if chunk_index in seen_indices:
            continue

        seen_indices.add(chunk_index)

        chunk = chunks[chunk_index]

        if not isinstance(chunk, str) or not chunk.strip():
            continue

        retrieved_chunks.append(chunk.strip())

    if not retrieved_chunks:
        raise RuntimeError(
            "No valid document passages were found. Check the search index."
        )

    # Combine retrieved chunks into one context
    context = "\n\n--- Relevant document passage ---\n\n".join(
        retrieved_chunks
    )

    question_lower = question.lower()

    # Exact definition matching

    definition_terms = {
    "average order value": "Average Order Value (AOV):",
    "aov": "Average Order Value (AOV):",
    "cancellation rate": "Cancellation Rate:",
    "refund rate": "Refund Rate:",
    "completed revenue": "Completed Revenue:",
    "kpi": "KPI:",
    "yoy": "Year-over-Year (YoY):",
    "year-over-year": "Year-over-Year (YoY):",
    "mom": "Month-over-Month (MoM):",
    "month-over-month": "Month-over-Month (MoM):",
    "rfm": "RFM Analysis:",
    "rfm analysis": "RFM Analysis:",
    "cohort": "Cohort Analysis:",
    "cohort analysis": "Cohort Analysis:",
    "anomaly": "Anomaly:",
    "business insight": "Business Insight:",
    "trend": "Trend:",
    "segmentation": "Segmentation:",
    "top-n": "Top-N:",
    "growth": "Growth:",
    "percentage change": "Percentage Change:",
    "absolute change": "Absolute Change:"
}


    if any(
        word in question_lower
        for word in ["definition", "meaning", "what does", "what is", "explain"]
    ):
        for term, heading in definition_terms.items():
            if term in question_lower:
                for chunk in chunks:
                    if isinstance(chunk, str) and chunk.startswith(heading):
                        return chunk

        return context

    prompt = f"""
Answer the question using ONLY the context below.

Context:
{context}

Question:
{question}

If the context does not contain the answer, say:
"I don't have enough information in the documents."

Do not invent information.

Answer:
"""

    return generate(prompt, provider=provider)
