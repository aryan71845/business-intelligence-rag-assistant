"""Zero-token integration checks for the LLM-to-SQL fallback.

The model responses below are fixtures. This verifies SQL extraction,
validation, execution, and result handling; it does not measure model quality.
"""

import json
import sqlite3
import sys
from pathlib import Path
from unittest.mock import patch

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from sql import llm_text_to_sql
from query_pipeline import analyze_question

DB_PATH = BASE_DIR / "business.db"
FRESH_QUESTIONS_PATH = Path(__file__).resolve().parent / "fallback_questions.json"

CASES = [
    {
        "question": "How many orders were refunded by Corporate customers in Q4 2025?",
        "generated_sql": """SELECT COUNT(*) AS refunded_orders
FROM orders o JOIN customers c ON c.customer_id = o.customer_id
WHERE LOWER(c.segment) = 'corporate' AND o.status = 'Refunded'
  AND o.order_date >= '2025-10-01' AND o.order_date < '2026-01-01'""",
        "oracle_sql": """SELECT COUNT(*) AS refunded_orders
FROM orders o JOIN customers c ON c.customer_id = o.customer_id
WHERE LOWER(c.segment) = 'corporate' AND o.status = 'Refunded'
  AND o.order_date >= '2025-10-01' AND o.order_date < '2026-01-01'""",
    },
    {
        "question": "How much completed revenue came from Electronics in Q2 2024?",
        "generated_sql": """SELECT SUM(CASE WHEN o.status = 'Completed' THEN o.revenue ELSE 0 END) AS completed_revenue
FROM orders o JOIN products p ON p.product_id = o.product_id
WHERE LOWER(p.category) = 'electronics'
  AND o.order_date >= '2024-04-01' AND o.order_date < '2024-07-01'""",
        "oracle_sql": """SELECT SUM(CASE WHEN o.status = 'Completed' THEN o.revenue ELSE 0 END) AS completed_revenue
FROM orders o JOIN products p ON p.product_id = o.product_id
WHERE LOWER(p.category) = 'electronics'
  AND o.order_date >= '2024-04-01' AND o.order_date < '2024-07-01'""",
    },
    {
        "question": "What is the monthly count of refunded orders in 2024?",
        "generated_sql": """SELECT SUBSTR(o.order_date, 1, 7) AS order_month,
       COUNT(CASE WHEN o.status = 'Refunded' THEN 1 END) AS refunded_orders
FROM orders o
WHERE o.order_date >= '2024-01-01' AND o.order_date < '2025-01-01'
GROUP BY SUBSTR(o.order_date, 1, 7)
ORDER BY order_month""",
        "oracle_sql": """SELECT SUBSTR(o.order_date, 1, 7) AS order_month,
       COUNT(CASE WHEN o.status = 'Refunded' THEN 1 END) AS refunded_orders
FROM orders o
WHERE o.order_date >= '2024-01-01' AND o.order_date < '2025-01-01'
GROUP BY SUBSTR(o.order_date, 1, 7)
ORDER BY order_month""",
    },
    {
        "question": "Count customers with at least three orders in 2025.",
        "generated_sql": """WITH customer_order_counts AS (
    SELECT o.customer_id, COUNT(*) AS order_count
    FROM orders o
    WHERE o.order_date >= '2025-01-01' AND o.order_date < '2026-01-01'
    GROUP BY o.customer_id
)
SELECT COUNT(*) AS qualifying_customers
FROM customer_order_counts
WHERE order_count >= 3""",
        "oracle_sql": """SELECT COUNT(*) FROM (
    SELECT customer_id
    FROM orders
    WHERE order_date >= '2025-01-01' AND order_date < '2026-01-01'
    GROUP BY customer_id
    HAVING COUNT(*) >= 3
)""",
    },
    {
        "question": "What share of orders were cancelled in Delhi during March 2025?",
        "generated_sql": """SELECT ROUND(100.0 * COUNT(CASE WHEN o.status = 'Cancelled' THEN 1 END)
       / NULLIF(COUNT(*), 0), 2) AS cancellation_rate
FROM orders o JOIN customers c ON c.customer_id = o.customer_id
WHERE LOWER(c.city) = 'delhi'
  AND o.order_date >= '2025-03-01' AND o.order_date < '2025-04-01'""",
        "oracle_sql": """SELECT ROUND(100.0 * COUNT(CASE WHEN o.status = 'Cancelled' THEN 1 END)
       / NULLIF(COUNT(*), 0), 2) AS cancellation_rate
FROM orders o JOIN customers c ON c.customer_id = o.customer_id
WHERE LOWER(c.city) = 'delhi'
  AND o.order_date >= '2025-03-01' AND o.order_date < '2025-04-01'""",
    },
]


def rows_close(actual, expected):
    if len(actual) != len(expected):
        return False
    for actual_row, expected_row in zip(actual, expected):
        if len(actual_row) != len(expected_row):
            return False
        for left, right in zip(actual_row, expected_row):
            if isinstance(left, (int, float)) and isinstance(right, (int, float)):
                if abs(float(left) - float(right)) > 0.01:
                    return False
            elif left != right:
                return False
    return True


def evaluate():
    passed = 0
    fallback_used = 0
    fresh_cases = json.loads(FRESH_QUESTIONS_PATH.read_text(encoding="utf-8"))
    cte_case = {
        "question": "Count customers with at least three orders in 2025.",
        "generated_sql": """WITH customer_order_counts AS (
    SELECT o.customer_id, COUNT(*) AS order_count
    FROM orders o
    WHERE o.order_date >= '2025-01-01' AND o.order_date < '2026-01-01'
    GROUP BY o.customer_id
)
SELECT COUNT(*) AS qualifying_customers
FROM customer_order_counts
WHERE order_count >= 3""",
        "oracle_sql": """SELECT COUNT(*) FROM (
    SELECT customer_id
    FROM orders
    WHERE order_date >= '2025-01-01' AND order_date < '2026-01-01'
    GROUP BY customer_id
    HAVING COUNT(*) >= 3
)""",
    }
    all_cases = CASES + fresh_cases + [cte_case]
    with sqlite3.connect(DB_PATH) as conn:
        for index, case in enumerate(all_cases, start=1):
            expected = conn.execute(case["oracle_sql"]).fetchall()
            try:
                with patch.object(
                    llm_text_to_sql,
                    "generate",
                    return_value=case["generated_sql"],
                ):
                    result = analyze_question(case["question"], provider="mock")
                fallback_used += result.sql_method == "llm"
                ok = (
                    result.sql is not None
                    and rows_close(result.rows, expected)
                )
            except Exception as error:
                ok = False
                print(f"{index:02d}. FAIL: {case['question']} ({type(error).__name__}: {error})")
                continue

            print(f"{index:02d}. {'PASS' if ok else 'FAIL'}: {case['question']}")
            if not ok:
                print(f"    method={result.sql_method}; rows={result.rows}")
            passed += int(ok)

    # A generated query must also be rejected early when it references an
    # unapproved table, even if the rest of the SQL is a SELECT.
    try:
        with patch.object(
            llm_text_to_sql,
            "generate",
            return_value="SELECT name FROM sqlite_master",
        ):
            llm_text_to_sql.generate_sql("List database objects", provider="mock")
        rejected_unsafe = False
    except ValueError:
        rejected_unsafe = True
    print(f"{len(all_cases) + 1:02d}. {'PASS' if rejected_unsafe else 'FAIL'}: reject an unapproved source table")
    passed += int(rejected_unsafe)

    try:
        with patch.object(
            llm_text_to_sql,
            "generate",
            return_value="""SELECT SUM(CASE WHEN o.status = 'Completed' THEN o.revenue ELSE 0 END)
FROM orders o WHERE o.order_date >= '2025-01-01' AND o.order_date < '2026-01-01'""",
        ):
            llm_text_to_sql.generate_sql(
                "What was completed revenue in Delhi in 2025?", provider="mock"
            )
        rejected_incomplete = False
    except ValueError:
        rejected_incomplete = True
    print(f"{len(all_cases) + 2:02d}. {'PASS' if rejected_incomplete else 'FAIL'}: reject SQL missing a requested city filter")
    passed += int(rejected_incomplete)

    total = len(all_cases) + 2
    print(f"\nPassed: {passed}/{total} (fixture integration; no live model calls)")
    print(f"Fresh reviewer-authored questions: {len(fresh_cases)}")
    print(f"LLM fallback path used: {fallback_used}/{len(all_cases)} fixture cases")
    return passed == total


if __name__ == "__main__":
    raise SystemExit(0 if evaluate() else 1)
