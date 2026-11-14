import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from query_pipeline import route_question


tests = [
    ("What was the completed revenue in 2025?", "SQL"),
    ("What was the AOV in 2025?", "SQL"),
    ("What was the cancellation rate in Delhi in 2025?", "SQL"),
    ("What was the business performance in 2025?", "SQL"),
    ("What was the business performance in March 2025?", "SQL"),
    ("What is revenue in Delhi?", "SQL"),
    ("Explain cancellation rate by city.", "SQL + RAG"),
    ("What does AOV mean for Electronics?", "SQL + RAG"),
    ("What does revenue mean in this dataset?", "RAG"),
    ("What is completed revenue?", "RAG"),
    ("What is AOV?", "RAG"),
    ("What is cancellation rate?", "RAG"),
    ("What is business performance?", "RAG"),
    ("What is the weather today?", "FALLBACK"),
]

correct = 0

for i, (question, expected) in enumerate(tests, 1):
    actual = route_question(question)
    status = "PASS" if actual == expected else "FAIL"

    if status == "PASS":
        correct += 1

    print(f"{i}. {status} | Expected: {expected} | Actual: {actual}")
    print(f"   {question}")

print("\n==============================")
print(f"ROUTING ACCURACY: {correct}/{len(tests)}")
print("==============================")
