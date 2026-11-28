
import json
import math
from pathlib import Path

from query_pipeline import analyze_question


BASE_DIR = Path(__file__).resolve().parent.parent

QUESTIONS_PATH = BASE_DIR / "evaluation" / "hr_benchmark_questions.json"
EXPECTED_PATH = BASE_DIR / "evaluation" / "hr_benchmark_expected_results.json"
CATALOG_PATH = BASE_DIR / "catalog" / "hr_analytics.json"

REPORT_PATH = BASE_DIR / "evaluation" / "hr_pipeline_benchmark_report.json"


def values_match(actual, expected):
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return math.isclose(
            actual,
            expected,
            rel_tol=1e-6,
            abs_tol=1e-6,
        )

    return actual == expected


def rows_match(actual_rows, expected_rows):
    if len(actual_rows) != len(expected_rows):
        return False, "Row count mismatch"

    for index, (actual, expected) in enumerate(
        zip(actual_rows, expected_rows)
    ):
        if len(actual) != len(expected):
            return False, f"Column count mismatch at row {index + 1}"

        for actual_value, expected_value in zip(actual, expected):
            if not values_match(actual_value, expected_value):
                return False, (
                    f"Value mismatch at row {index + 1}: "
                    f"actual={actual_value}, expected={expected_value}"
                )

    return True, "Matched"


def main():
    with open(QUESTIONS_PATH, "r", encoding="utf-8") as file:
        benchmark = json.load(file)

    with open(EXPECTED_PATH, "r", encoding="utf-8") as file:
        expected_data = json.load(file)

    questions = benchmark["questions"]
    expected_results = {
        item["id"]: item
        for item in expected_data["results"]
    }

    if len(questions) != 25 or len(expected_results) != 25:
        raise ValueError("Expected exactly 25 benchmark questions and results.")

    report = []
    passed = 0
    failed = 0

    print("\n========== HR PIPELINE BENCHMARK ==========\n")

    for question_data in questions:
        question_id = question_data["id"]
        question = question_data["question"]
        expected = expected_results[question_id]

        print(f"Running {question_id}: {question}")

        try:
            result = analyze_question(
                question,
                catalog_path=CATALOG_PATH,
            )

            actual_rows = result.rows or []
            expected_rows = [
                list(row.values())
                for row in expected["expected_results"]
            ]

            if result.route != "SQL":
                status = "FAIL"
                details = f"Unexpected route: {result.route}"

            elif not actual_rows and expected_rows:
                status = "FAIL"
                details = "Pipeline returned no result rows."

            else:
                matched, details = rows_match(
                    actual_rows,
                    expected_rows,
                )

                status = "PASS" if matched else "FAIL"

            if status == "PASS":
                passed += 1
            else:
                failed += 1

            print(
                f"{status} | {question_id} | "
                f"Expected rows: {len(expected_rows)} | "
                f"Actual rows: {len(actual_rows)}"
            )

            if status == "FAIL":
                print(f"  Reason: {details}")
                print(f"  SQL: {result.sql}")

            report.append({
                "id": question_id,
                "question": question,
                "status": status,
                "route": result.route,
                "sql": result.sql,
                "sql_method": result.sql_method,
                "expected_row_count": len(expected_rows),
                "actual_row_count": len(actual_rows),
                "details": details,
            })

        except Exception as exc:
            failed += 1

            print(f"FAIL | {question_id} | {type(exc).__name__}: {exc}")

            report.append({
                "id": question_id,
                "question": question,
                "status": "ERROR",
                "error": f"{type(exc).__name__}: {exc}",
            })

    output = {
        "dataset": "hr_analytics",
        "total_questions": len(questions),
        "passed": passed,
        "failed": failed,
        "accuracy_percent": round(
            passed / len(questions) * 100,
            2,
        ),
        "results": report,
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4, ensure_ascii=False)

    print("\n========== FINAL RESULTS ==========")
    print(f"Total questions: {len(questions)}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Accuracy: {output['accuracy_percent']}%")
    print(f"Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
