from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import requests
import os

# ---------------- FILE PATHS ----------------

INDEX_FILE = "rag/faiss_index.bin"
CHUNKS_FILE = "rag/chunks.npy"

# ---------------- EMBEDDING MODEL ----------------

model = SentenceTransformer("all-MiniLM-L6-v2")


# ---------------- LOAD / CREATE INDEX ----------------

if os.path.exists(INDEX_FILE) and os.path.exists(CHUNKS_FILE):

    # Load existing FAISS index
    index = faiss.read_index(INDEX_FILE)

    # Load saved document chunks
    chunks = np.load(CHUNKS_FILE, allow_pickle=True).tolist()

else:

    # Read documents
    with open("documents/kpi_definitions.txt", "r") as file:
        text = file.read()

    chunks = text.split("\n\n")

    # Create embeddings only once
    embeddings = model.encode(chunks)

    # Create FAISS index
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings).astype("float32"))

    # Save index and chunks
    faiss.write_index(index, INDEX_FILE)
    np.save(CHUNKS_FILE, np.array(chunks, dtype=object))

    print("RAG index created and saved.")


# ---------------- GET QUESTION ----------------

import sys

question = sys.stdin.read().strip()


# ---------------- SEARCH ----------------

question_embedding = model.encode([question])

distances, indices = index.search(
    np.array(question_embedding).astype("float32"),
    k=1
)

context = chunks[indices[0][0]]


# ---------------- DEFINITION QUESTIONS ----------------

if any(
    word in question.lower()
    for word in ["definition", "meaning", "what does"]
):

    print("\nRetrieved Context:")
    print(context)

    print("\nAnswer:")
    print(context)

    sys.exit()


# ---------------- LLM ANSWER ----------------

prompt = f"""
Answer the question using ONLY the context below.

Context:
{context}

Question:
{question}

If the context does not contain the answer, say:
"I don't have enough information in the documents."

- If the question asks for a definition or meaning, answer using the retrieved context exactly.
- Do not reinterpret, expand, or change the definition.
- Do not invent information that is not present in the retrieved context.

Answer:
"""


response = requests.post(
    "http://localhost:11434/api/generate",
    json={
        "model": "llama3.2:3b",
        "prompt": prompt,
        "stream": False
    }
)

answer = response.json()["response"]


# ---------------- OUTPUT ----------------

print("\nRetrieved Context:")
print(context)

print("\nAnswer:")
print(answer)