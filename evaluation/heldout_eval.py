"""Score a diagnostic development set against direct SQLite oracles.

This measures language/query coverage on the bundled database; it is not a
new-dataset or live-LLM benchmark. Provider calls are deliberately disabled.
"""

import json
import sqlite3
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from query_pipeline import analyze_question
from sql import llm_text_to_sql

DB_PATH = BASE_DIR / "business.db"
QUESTIONS_PATH = Path(__file__).resolve().parent / "heldout_questions.json"
TOLERANCE = 0.01


def disable_provider(prompt, provider=None):
    raise RuntimeError("Provider calls are disabled in the held-out evaluation.")


def close(left, right):
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right)) <= TOLERANCE
    return str(left) == str(right)


def same_rows(actual, expected):
    if actual is None or len(actual) != len(expected):
        return False
    return all(
        len(actual_row) == len(expected_row)
        and all(close(a, e) for a, e in zip(actual_row, expected_row))
        for actual_row, expected_row in zip(actual, expected)
    )


def evaluate():
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    llm_text_to_sql.generate = disable_provider
    conn = sqlite3.connect(DB_PATH)
    passed = failed = unsupported = 0

    print("DEVELOPMENT QUESTIONS — bundled synthetic data; no provider calls")
    try:
        for item in questions:
            expected = [
                list(row)
                for row in conn.execute(item["oracle_sql"]).fetchall()
            ]
            result = analyze_question(item["question"], provider="ollama")

            if result.sql is None or result.rows is None:
                status = "UNSUPPORTED"
                unsupported += 1
            elif same_rows(result.rows, expected):
                status = "PASS"
                passed += 1
            else:
                status = "FAIL"
                failed += 1

            print(f"{item['id']:02d}. {status}: {item['question']}")
    finally:
        conn.close()

    total = len(questions)
    print(f"\nMatched: {passed}/{total} | Failed: {failed} | Unsupported: {unsupported}")
    print("Unsupported questions remain in the denominator.")


if __name__ == "__main__":
    evaluate()
