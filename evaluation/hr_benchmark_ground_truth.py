
import json
import sqlite3
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

DB_PATH = (
    BASE_DIR
    / "data"
    / "benchmarks"
    / "hr_analytics"
    / "hr_analytics.db"
)

QUESTIONS_PATH = (
    BASE_DIR
    / "evaluation"
    / "hr_benchmark_questions.json"
)

OUTPUT_PATH = (
    BASE_DIR
    / "evaluation"
    / "hr_benchmark_expected_results.json"
)


GROUND_TRUTH_SQL = {
    "HR01": """
        SELECT COUNT(*) AS total_employees
        FROM employees
    """,

    "HR02": """
        SELECT COUNT(*) AS active_employees
        FROM employees
        WHERE employment_status = 'Active'
    """,

    "HR03": """
        SELECT ROUND(AVG(salary), 2) AS average_salary
        FROM employees
    """,

    "HR04": """
        SELECT COUNT(*) AS total_departments
        FROM departments
    """,

    "HR05": """
        SELECT ROUND(AVG(performance_score), 2) AS average_performance_score
        FROM performance_reviews
    """,

    "HR06": """
        SELECT
            d.department_name,
            COUNT(e.employee_id) AS employee_count
        FROM departments d
        LEFT JOIN employees e
            ON d.department_id = e.department_id
        GROUP BY d.department_id, d.department_name
        ORDER BY employee_count DESC, d.department_name
    """,

    "HR07": """
        SELECT
            d.department_name,
            ROUND(AVG(e.salary), 2) AS average_salary
        FROM departments d
        JOIN employees e
            ON d.department_id = e.department_id
        GROUP BY d.department_id, d.department_name
        ORDER BY average_salary DESC
    """,

    "HR08": """
        SELECT
            employment_status,
            COUNT(*) AS employee_count
        FROM employees
        GROUP BY employment_status
        ORDER BY employment_status
    """,

    "HR09": """
        SELECT COUNT(*) AS employees_above_100000
        FROM employees
        WHERE salary > 100000
    """,

    "HR10": """
        SELECT
            d.department_name,
            ROUND(AVG(e.salary), 2) AS average_salary
        FROM departments d
        JOIN employees e
            ON d.department_id = e.department_id
        GROUP BY d.department_id, d.department_name
        HAVING AVG(e.salary) > 100000
        ORDER BY average_salary DESC
    """,

    "HR11": """
        SELECT
            e.employee_id,
            e.job_title,
            d.department_name
        FROM employees e
        JOIN departments d
            ON e.department_id = d.department_id
        ORDER BY e.employee_id
    """,

    "HR12": """
        SELECT
            manager_id,
            COUNT(*) AS direct_reports
        FROM employees
        WHERE manager_id IS NOT NULL
        GROUP BY manager_id
        ORDER BY direct_reports DESC, manager_id
    """,

    "HR13": """
        SELECT
            d.department_name,
            ROUND(SUM(e.salary), 2) AS total_salary_expenditure
        FROM departments d
        JOIN employees e
            ON d.department_id = e.department_id
        GROUP BY d.department_id, d.department_name
        ORDER BY total_salary_expenditure DESC
        LIMIT 1
    """,

    "HR14": """
        SELECT
            d.department_name,
            ROUND(AVG(pr.performance_score), 2) AS average_performance_score
        FROM departments d
        JOIN employees e
            ON d.department_id = e.department_id
        JOIN performance_reviews pr
            ON e.employee_id = pr.employee_id
        GROUP BY d.department_id, d.department_name
        ORDER BY average_performance_score DESC
    """,

    "HR15": """
        SELECT DISTINCT employee_id
        FROM performance_reviews
        WHERE rating = 'Outstanding'
        ORDER BY employee_id
    """,

    "HR16": """
        SELECT
            strftime('%Y', hire_date) AS hire_year,
            COUNT(*) AS employees_hired
        FROM employees
        GROUP BY hire_year
        ORDER BY hire_year
    """,

    "HR17": """
        SELECT COUNT(*) AS employees_hired_in_2025
        FROM employees
        WHERE hire_date >= '2025-01-01'
          AND hire_date < '2026-01-01'
    """,

    "HR18": """
        SELECT
            strftime('%Y', review_date) AS review_year,
            COUNT(*) AS total_reviews
        FROM performance_reviews
        GROUP BY review_year
        ORDER BY review_year
    """,

    "HR19": """
        SELECT
            period_month,
            ROUND(AVG(attendance_rate), 4) AS average_attendance_rate
        FROM attendance_monthly
        GROUP BY period_month
        ORDER BY period_month
    """,

    "HR20": """
        SELECT
            strftime('%Y', termination_date) AS termination_year,
            COUNT(*) AS terminated_employees
        FROM employees
        WHERE termination_date IS NOT NULL
        GROUP BY termination_year
        ORDER BY termination_year
    """,

    "HR21": """
        SELECT
            employee_id,
            salary
        FROM employees
        ORDER BY salary DESC, employee_id
        LIMIT 5
    """,

    "HR22": """
        SELECT
            d.department_name,
            ROUND(AVG(e.salary), 2) AS average_salary,
            RANK() OVER (ORDER BY AVG(e.salary) DESC) AS department_rank
        FROM departments d
        JOIN employees e
            ON d.department_id = e.department_id
        GROUP BY d.department_id, d.department_name
        ORDER BY department_rank, d.department_name
    """,

    "HR23": """
        SELECT
            e.employee_id,
            ROUND(AVG(pr.performance_score), 2) AS average_performance_score
        FROM employees e
        JOIN performance_reviews pr
            ON e.employee_id = pr.employee_id
        GROUP BY e.employee_id
        ORDER BY average_performance_score DESC, e.employee_id
        LIMIT 5
    """,

    "HR24": """
        SELECT
            d.department_name,
            ROUND(
                1.0 * SUM(a.absent_days) / NULLIF(SUM(a.working_days), 0),
                4
            ) AS absence_rate
        FROM departments d
        JOIN employees e
            ON d.department_id = e.department_id
        JOIN attendance_monthly a
            ON e.employee_id = a.employee_id
        GROUP BY d.department_id, d.department_name
        ORDER BY absence_rate DESC
    """,

    "HR25": """
        SELECT
            e.employee_id,
            COUNT(pr.review_id) AS review_count
        FROM employees e
        JOIN performance_reviews pr
            ON e.employee_id = pr.employee_id
        GROUP BY e.employee_id
        HAVING COUNT(pr.review_id) > 1
        ORDER BY review_count DESC, e.employee_id
    """
}


def generate_ground_truth():

    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")

    with open(QUESTIONS_PATH, "r", encoding="utf-8") as file:
        benchmark = json.load(file)

    questions = benchmark["questions"]

    if len(questions) != 25:
        raise ValueError(
            f"Expected 25 questions, found {len(questions)}"
        )

    expected_results = []

    with sqlite3.connect(DB_PATH) as conn:

        for question in questions:

            question_id = question["id"]

            if question_id not in GROUND_TRUTH_SQL:
                raise ValueError(
                    f"Missing ground-truth SQL for {question_id}"
                )

            sql = GROUND_TRUTH_SQL[question_id]

            cursor = conn.execute(sql)

            columns = [
                description[0]
                for description in cursor.description
            ]

            rows = [
                dict(zip(columns, row))
                for row in cursor.fetchall()
            ]

            expected_results.append({
                "id": question_id,
                "category": question["category"],
                "question": question["question"],
                "sql": sql.strip(),
                "expected_row_count": len(rows),
                "expected_results": rows
            })

            print(
                f"{question_id}: PASS "
                f"({len(rows)} result rows)"
            )

    output = {
        "dataset": "hr_analytics",
        "total_questions": len(expected_results),
        "results": expected_results
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4, ensure_ascii=False)

    print("\n========== GROUND TRUTH COMPLETE ==========")
    print(f"Questions processed: {len(expected_results)}")
    print(f"Output saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    generate_ground_truth()
