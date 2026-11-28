import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from rag.rag_engine import load_model, load_rag_index

model = load_model()
index, chunks = load_rag_index()

test_cases = [
    ("What is Average Order Value?", True),
    ("How is refund rate calculated?", True),
    ("Explain cohort analysis.", True),
    ("What does customer segmentation mean?", True),
    ("Explain month over month growth.", True),
    ("What is the weather today?", False),
    ("Who won the latest cricket match?", False),
    ("What is the current stock price?", False),
    ("What is year over year growth?", True),
    ("What does RFM analysis mean?", True),
    ("Explain business insight.", True),
    ("What is month over month (MoM)?", True),
    ("Explain percentage change.", True),
]

threshold = 0.30

for question, should_be_relevant in test_cases:

    embedding = model.encode(
        [question],
        normalize_embeddings=True
    ).astype("float32")

    scores, indices = index.search(embedding, k=1)

    score = float(scores[0][0])
    retrieved_chunk = chunks[int(indices[0][0])]

    passed = (
        score >= threshold
        if should_be_relevant
        else score < threshold
    )

    print("\nQuestion:", question)
    print("Expected relevant:", should_be_relevant)
    print("Similarity score:", round(score, 3))
    print("Retrieved:", retrieved_chunk[:100])
    print("Test:", "PASS" if passed else "CHECK")