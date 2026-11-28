import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from rag.rag_engine import load_model, load_rag_index

model = load_model()
index, chunks = load_rag_index()

questions = [
    "What is Average Order Value?",
    "What is the weather today?"
]

for question in questions:
    embeddings = model.encode(
        [question],
        normalize_embeddings=True
    ).astype("float32")

    scores, indices = index.search(embeddings, k=3)

    print("\nQuestion:", question)

    for score, index_id in zip(scores[0], indices[0]):
        print(
            "Score:", round(float(score), 3),
            "| Chunk:", chunks[int(index_id)][:70]
        )