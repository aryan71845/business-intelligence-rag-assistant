import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from rag.rag_engine import ask_rag

questions = [
    "What is cohort analysis?",
    "Explain customer segmentation."
]

for question in questions:
    print("\n" + "=" * 60)
    print("Question:", question)
    print("Answer:", ask_rag(question))