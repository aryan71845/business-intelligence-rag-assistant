from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import json


INDEX_FILE = "rag/faiss_index.bin"
CHUNKS_FILE = "rag/chunks.json"

DOCUMENT_FILES = [
    "documents/kpi_definitions.txt",
    "documents/business_concepts.txt"
]


# ---------------- LOAD DOCUMENTS ----------------

text = ""

for file_path in DOCUMENT_FILES:
    with open(file_path, "r", encoding="utf-8") as file:
        text += file.read() + "\n\n"


# ---------------- CREATE CHUNKS ----------------

chunks = [
    chunk.strip()
    for chunk in text.split("\n\n")
    if chunk.strip()
]

print("Number of chunks:", len(chunks))


# ---------------- LOAD EMBEDDING MODEL ----------------

model = SentenceTransformer("all-MiniLM-L6-v2")


# ---------------- CREATE EMBEDDINGS ----------------

embeddings = model.encode(
    chunks,
    normalize_embeddings=True
)

print("Embedding shape:", embeddings.shape)


# ---------------- CREATE FAISS INDEX ----------------

index = faiss.IndexFlatIP(embeddings.shape[1])

index.add(
    np.array(embeddings).astype("float32")
)


# ---------------- SAVE ----------------

faiss.write_index(index, INDEX_FILE)

CHUNKS_FILE = "rag/chunks.json"

with open(CHUNKS_FILE, "w", encoding="utf-8") as file:
    json.dump(chunks, file, ensure_ascii=False, indent=2)


print("FAISS index rebuilt successfully.")
print("Saved:", INDEX_FILE)
print("Saved:", CHUNKS_FILE)