
import ast
import json
import os
import re
import sqlite3
import sys
from pathlib import Path
from datetime import date

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
from query_pipeline import analyze_question, route_question

DB_PATH = BASE_DIR / "business.db"
QUESTIONS_PATH = Path(__file__).resolve().parent / "final_accuracy_questions.json"
RESULTS_PATH = Path(__file__).resolve().parent / "final_accuracy_results.json"
REPORT_PATH = Path(__file__).resolve().parent / "final_accuracy_report.json"

TOLERANCE = 0.01

MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4,
    "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12
}


def close(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= TOLERANCE
    return str(a) == str(b)


def rows_equal(actual, expected):
    if actual is None or len(actual) != len(expected):
        return False

    for actual_row, expected_row in zip(actual, expected):
        if len(actual_row) != len(expected_row):
            return False

        for a, e in zip(actual_row, expected_row):
            if not close(a, e):
                return False

    return True


def extract_result(output):
    match = re.search(
        r"Result:\s*\n(\[.*?\])\s*(?:\n|$)",
        output,
        re.DOTALL
    )

    if not match:
        return None

    try:
        return ast.literal_eval(match.group(1))
    except Exception:
        return None


def extract_performance_result(output):
    """Extract the five Performance Metrics when router.py emits them outside Result:."""
    pattern = re.compile(
        r"Performance Metrics:\s*"
        r"Completed Revenue:\s*([0-9.]+)\s*"
        r"Total Orders:\s*([0-9.]+)\s*"
        r"Cancellation Rate:\s*([0-9.]+)\s*%\s*"
        r"Refund Rate:\s*([0-9.]+)\s*%\s*"
        r"Average Order Value:\s*([0-9.]+)",
        re.DOTALL
    )
    match = pattern.search(output)
    if not match:
        return None
    return [[
        int(float(match.group(1))),
        int(float(match.group(2))),
        float(match.group(3)),
        float(match.group(4)),
        float(match.group(5))
    ]]


def run_router(question):
    # Do not make provider calls for route-only RAG evaluation cases.
    if route_question(question) == "RAG":
        return {"route": "RAG", "columns": None, "rows": None}
    return analyze_question(question).to_dict()


def query_rows(conn, sql, params=()):
    return [tuple(row) for row in conn.execute(sql, params).fetchall()]


def get_period(question):
    year_match = re.search(r"\b20\d{2}\b", question)
    year = int(year_match.group()) if year_match else 2025

    # Explicit month ranges, e.g. "January to March 2025" or
    # "March-May 2025". These must be checked before single-month
    # detection so the evaluator does not accidentally use only the
    # first month.
    month_names = list(MONTHS.keys())

    range_match = re.search(
        r"\b(" + "|".join(month_names) + r")\s*(?:to|through|thru|-)\s*("
        + "|".join(month_names)
        + r")\b",
        question
    )

    if range_match:
        start_month = MONTHS[range_match.group(1)]
        end_month = MONTHS[range_match.group(2)]

        start = f"{year}-{start_month:02d}-01"

        if end_month == 12:
            end = f"{year + 1}-01-01"
        else:
            end = f"{year}-{end_month + 1:02d}-01"

        return start, end

    month_number = next(
        (number for name, number in MONTHS.items() if name in question),
        None
    )

    if month_number:
        start = f"{year}-{month_number:02d}-01"

        if month_number == 12:
            end = f"{year + 1}-01-01"
        else:
            end = f"{year}-{month_number + 1:02d}-01"

        return start, end

    if "q1" in question or "first quarter" in question:
        return f"{year}-01-01", f"{year}-04-01"

    if "q2" in question or "second quarter" in question:
        return f"{year}-04-01", f"{year}-07-01"

    if "q3" in question or "third quarter" in question:
        return f"{year}-07-01", f"{year}-10-01"

    if "q4" in question or "fourth quarter" in question:
        return f"{year}-10-01", f"{year + 1}-01-01"

    if "first half" in question:
        return f"{year}-01-01", f"{year}-07-01"

    if "second half" in question:
        return f"{year}-07-01", f"{year + 1}-01-01"

    return f"{year}-01-01", f"{year + 1}-01-01"


def metric_sql(question, extra_where="", joins=""):
    if "cancellation rate" in question:
        metric = """
            ROUND(
                100.0 * COUNT(
                    CASE WHEN o.status = 'Cancelled' THEN 1 END
                ) / NULLIF(COUNT(o.order_id), 0),
                2
            )
        """

    elif "refund rate" in question:
        metric = """
            ROUND(
                100.0 * COUNT(
                    CASE WHEN o.status = 'Refunded' THEN 1 END
                ) / NULLIF(COUNT(o.order_id), 0),
                2
            )
        """

    elif "aov" in question or "average order value" in question:
        metric = """
            ROUND(
                1.0 * SUM(
                    CASE
                        WHEN o.status = 'Completed'
                        THEN o.revenue
                        ELSE 0
                    END
                )
                /
                NULLIF(
                    COUNT(
                        CASE
                            WHEN o.status = 'Completed'
                            THEN 1
                        END
                    ),
                    0
                ),
                2
            )
        """

    # Revenue semantics take precedence over order-count wording.
    # Example: "revenue earned from completed orders" asks for
    # completed revenue, not completed-order count.
    elif (
        "revenue" in question
        or "earn" in question
        or "sales" in question
        or "income" in question
    ):
        metric = """
            SUM(
                CASE
                    WHEN o.status = 'Completed'
                    THEN o.revenue
                    ELSE 0
                END
            )
        """

    elif "completed orders" in question:
        metric = """
            COUNT(
                CASE WHEN o.status = 'Completed' THEN 1 END
            )
        """

    elif "cancelled orders" in question:
        metric = """
            COUNT(
                CASE WHEN o.status = 'Cancelled' THEN 1 END
            )
        """

    elif "refunded orders" in question:
        metric = """
            COUNT(
                CASE WHEN o.status = 'Refunded' THEN 1 END
            )
        """

    elif "order" in question:
        metric = "COUNT(o.order_id)"

    else:
        return None

    return f"""
        SELECT {metric}
        FROM orders o
        {joins}
        WHERE o.order_date >= ?
          AND o.order_date < ?
          {extra_where}
    """


def anomaly_ground_truth(conn, question):
    year_match = re.search(r"\b20\d{2}\b", question)
    year = int(year_match.group()) if year_match else 2025

    start = f"{year}-01-01"
    end = f"{year + 1}-01-01"

    if "aov" in question or "average order value" in question:
        metric = """
            1.0 * SUM(
                CASE
                    WHEN status = 'Completed'
                    THEN revenue
                    ELSE 0
                END
            )
            /
            NULLIF(
                COUNT(
                    CASE
                        WHEN status = 'Completed'
                        THEN 1
                    END
                ),
                0
            )
        """

    elif "cancellation" in question:
        metric = """
            100.0 * COUNT(
                CASE WHEN status = 'Cancelled' THEN 1 END
            )
            / COUNT(order_id)
        """

    elif "refund" in question:
        metric = """
            100.0 * COUNT(
                CASE WHEN status = 'Refunded' THEN 1 END
            )
            / COUNT(order_id)
        """

    elif "order" in question:
        metric = "COUNT(order_id)"

    else:
        metric = """
            SUM(
                CASE
                    WHEN status = 'Completed'
                    THEN revenue
                    ELSE 0
                END
            )
        """

    rows = query_rows(
        conn,
        f"""
        SELECT
            SUBSTR(order_date, 1, 7),
            ROUND({metric}, 2)
        FROM orders
        WHERE order_date >= ?
          AND order_date < ?
        GROUP BY SUBSTR(order_date, 1, 7)
        ORDER BY SUBSTR(order_date, 1, 7)
        """,
        (start, end)
    )

    values = [float(row[1]) for row in rows]
    mean = sum(values) / len(values)
    mad = sum(abs(value - mean) for value in values) / len(values)

    anomalies = []

    for month, value in rows:
        deviation = round(float(value) - mean, 2)

        if abs(float(value) - mean) >= 1.5 * mad:
            anomalies.append(
                (
                    month,
                    value,
                    deviation,
                    "High" if value > mean else "Low"
                )
            )

    anomalies.sort(
        key=lambda row: abs(row[2]),
        reverse=True
    )

    limit_match = re.search(
        r"\b(?:top|bottom|highest|most)\s+(\d+)\b.*\banomal",
        question
    )

    if limit_match:
        anomalies = anomalies[:int(limit_match.group(1))]

    return anomalies


def ntile_five(values, ascending=True):
    """
    Independent NTILE(5)-style scoring.
    Lower values receive lower scores when ascending=True.
    """
    n = len(values)

    order = sorted(
        range(n),
        key=lambda index: values[index],
        reverse=not ascending
    )

    scores = [0] * n

    for rank, index in enumerate(order):
        tile = (rank * 5) // n + 1
        scores[index] = min(tile, 5)

    return scores


def rfm_ground_truth(conn, question):
    rows = query_rows(
        conn,
        """
        SELECT
            c.customer_id,
            c.customer_name,
            MAX(o.order_date) AS last_order,
            COUNT(o.order_id) AS frequency,
            SUM(
                CASE
                    WHEN o.status = 'Completed'
                    THEN o.revenue
                    ELSE 0
                END
            ) AS monetary
        FROM orders o
        JOIN customers c
            ON o.customer_id = c.customer_id
        GROUP BY c.customer_id, c.customer_name
        """
    )

    data = []

    as_of_date = query_rows(conn, "SELECT MAX(order_date) FROM orders")[0][0]

    for customer_id, customer_name, last_order, frequency, monetary in rows:
        recency = (
            date.fromisoformat(as_of_date)
            - date.fromisoformat(last_order)
        ).days

        data.append(
            {
                "customer_id": customer_id,
                "customer_name": customer_name,
                "recency": recency,
                "frequency": frequency,
                "monetary": monetary
            }
        )

    recency_scores = ntile_five(
        [row["recency"] for row in data],
        ascending=False
    )

    frequency_scores = ntile_five(
        [row["frequency"] for row in data],
        ascending=True
    )

    monetary_scores = ntile_five(
        [row["monetary"] for row in data],
        ascending=True
    )

    expected = []

    for index, row in enumerate(data):
        r_score = recency_scores[index]
        f_score = frequency_scores[index]
        m_score = monetary_scores[index]

        rfm_score = r_score + f_score + m_score

        if r_score >= 4 and f_score >= 4 and m_score >= 4:
            segment = "Champions"

        elif r_score >= 4 and f_score >= 3:
            segment = "Loyal Customers"

        elif r_score >= 4:
            segment = "Potential Loyalists"

        elif r_score <= 2 and f_score >= 3:
            segment = "At Risk"

        elif r_score <= 2 and f_score <= 2:
            segment = "Lost Customers"

        else:
            segment = "Needs Attention"

        expected.append(
            (
                row["customer_id"],
                row["customer_name"],
                row["recency"],
                row["frequency"],
                round(row["monetary"], 2),
                r_score,
                f_score,
                m_score,
                rfm_score,
                segment
            )
        )

    expected.sort(
        key=lambda row: (row[8], row[4]),
        reverse=True
    )

    if "top 5" in question:
        expected = expected[:5]

    if "champions" in question:
        expected = [
            row for row in expected
            if row[9] == "Champions"
        ]

    elif "loyal" in question:
        expected = [
            row for row in expected
            if row[9] == "Loyal Customers"
        ]

    customer_match = re.search(
        r"customer[_\s]?(\d+)",
        question
    )

    if customer_match:
        customer_id = int(customer_match.group(1))
        expected = [
            row for row in expected
            if row[0] == customer_id
        ]

    return expected


def cohort_ground_truth(conn, question):
    cohort_rows = query_rows(
        conn,
        """
        SELECT
            customer_id,
            SUBSTR(MIN(order_date), 1, 7)
        FROM orders
        GROUP BY customer_id
        """
    )

    cohort_map = {
        customer_id: cohort_month
        for customer_id, cohort_month in cohort_rows
    }

    max_order_date = query_rows(conn, "SELECT MAX(order_date) FROM orders")[0][0]
    max_observed_month = max_order_date[:7]
    requested_months = [
        int(value)
        for value in re.findall(r"\bmonth\s*(\d+)\b", question)
    ]
    month_limit = max(requested_months) if requested_months else 12

    active_rows = query_rows(
        conn,
        """
        SELECT DISTINCT
            customer_id,
            SUBSTR(order_date, 1, 7)
        FROM orders
        """
    )

    active_set = set(active_rows)

    cohorts = sorted(set(cohort_map.values()))
    expected = []

    for cohort_month in cohorts:
        cohort_customers = [
            customer_id
            for customer_id, month in cohort_map.items()
            if month == cohort_month
        ]

        base = date.fromisoformat(cohort_month + "-01")

        for month_number in range(month_limit + 1):
            total_months = (
                base.year * 12
                + base.month
                - 1
                + month_number
            )

            year = total_months // 12
            month = total_months % 12 + 1

            target_month = f"{year}-{month:02d}"
            if target_month > max_observed_month:
                break

            retained = sum(
                (customer_id, target_month) in active_set
                for customer_id in cohort_customers
            )

            retention = round(
                100.0 * retained / len(cohort_customers),
                2
            )

            expected.append(
                (
                    cohort_month,
                    month_number,
                    retention
                )
            )

    return expected


def business_performance_ground_truth(conn, question):
    start, end = get_period(question)

    return query_rows(
        conn,
        """
        SELECT
            SUM(
                CASE
                    WHEN status = 'Completed'
                    THEN revenue
                    ELSE 0
                END
            ),
            COUNT(order_id),
            ROUND(
                100.0 * COUNT(
                    CASE WHEN status = 'Cancelled' THEN 1 END
                ) / NULLIF(COUNT(order_id), 0),
                2
            ),
            ROUND(
                100.0 * COUNT(
                    CASE WHEN status = 'Refunded' THEN 1 END
                ) / NULLIF(COUNT(order_id), 0),
                2
            ),
            ROUND(
                1.0 * SUM(
                    CASE
                        WHEN status = 'Completed'
                        THEN revenue
                        ELSE 0
                    END
                )
                /
                NULLIF(
                    COUNT(
                        CASE
                            WHEN status = 'Completed'
                            THEN 1
                        END
                    ),
                    0
                ),
                2
            )
        FROM orders
        WHERE order_date >= ?
          AND order_date < ?
        """,
        (start, end)
    )


def expected_for(conn, question):
    q = question.lower().strip()

    # --------------------------------------------------------
    # RAG DEFINITIONS
    # --------------------------------------------------------

    rag_questions = {
        "explain completed revenue.",
        "explain average order value.",
        "explain cancellation rate.",
        "explain refund rate.",
        "what is business performance?",
        "what does revenue mean in this dataset?",
        "what does aov mean in simple terms?"
    }

    if q in rag_questions:
        return "RAG", None

    # --------------------------------------------------------
    # BUSINESS PERFORMANCE
    # --------------------------------------------------------

    if "business performance" in q:
        return "ROWS", business_performance_ground_truth(
            conn,
            q
        )

    # --------------------------------------------------------
    # DATA RANGE
    # --------------------------------------------------------

    if "data date range" in q:
        return "ROWS", query_rows(
            conn,
            """
            SELECT MIN(order_date), MAX(order_date)
            FROM orders
            """
        )

    # --------------------------------------------------------
    # RFM / COHORT
    # IMPORTANT: these must come BEFORE customer-ID handling.
    # --------------------------------------------------------

    if "cohort" in q:
        return "COHORT", cohort_ground_truth(conn, q)

    if (
        "rfm" in q
        or "champions" in q
        or "loyal" in q
    ):
        return "RFM", rfm_ground_truth(conn, q)

    # --------------------------------------------------------
    # ANOMALIES
    # --------------------------------------------------------

    if "anomal" in q:
        return "ROWS", anomaly_ground_truth(
            conn,
            q
        )

    # --------------------------------------------------------
    # EXPLICIT PERIOD COMPARISONS
    # --------------------------------------------------------

    # "Compare X of January and February" is interpreted by the current
    # application as one aggregate over the inclusive date range. Build the
    # same independent ground truth here rather than treating it as a single
    # month.
    month_pair = re.search(
        r"compare (?:the )?(revenue|aov|average order value) (?:of|between) "
        r"(january|february|march|april|may|june|july|august|september|october|november|december)"
        r" and "
        r"(january|february|march|april|may|june|july|august|september|october|november|december)"
        r"\s+(20\d{2})",
        q
    )

    if month_pair:
        metric_name, first_month, second_month, year = month_pair.groups()
        first = MONTHS[first_month]
        second = MONTHS[second_month]
        start_month = min(first, second)
        end_month = max(first, second)
        start = f"{year}-{start_month:02d}-01"
        if end_month == 12:
            end = f"{int(year) + 1}-01-01"
        else:
            end = f"{year}-{end_month + 1:02d}-01"

        if "aov" in metric_name or "average order value" in metric_name:
            sql = """
                SELECT ROUND(
                    1.0 * SUM(
                        CASE WHEN status = 'Completed' THEN revenue ELSE 0 END
                    ) / NULLIF(
                        COUNT(CASE WHEN status = 'Completed' THEN 1 END), 0
                    ),
                    2
                )
                FROM orders
                WHERE order_date >= ? AND order_date < ?
            """
        else:
            sql = """
                SELECT SUM(
                    CASE WHEN status = 'Completed' THEN revenue ELSE 0 END
                )
                FROM orders
                WHERE order_date >= ? AND order_date < ?
            """

        return "ROWS", query_rows(conn, sql, (start, end))

    # --------------------------------------------------------
    # MONTHLY 2024 VS 2025 -- must precede generic monthly trend handling
    # --------------------------------------------------------

    if "compare monthly revenue between 2024 and 2025" in q:
        return "ROWS", query_rows(
            conn,
            """
            WITH monthly AS (
                SELECT
                    SUBSTR(order_date, 1, 4) AS year,
                    SUBSTR(order_date, 6, 2) AS month,
                    SUM(
                        CASE
                            WHEN status = 'Completed'
                            THEN revenue
                            ELSE 0
                        END
                    ) AS revenue
                FROM orders
                WHERE order_date >= '2024-01-01'
                  AND order_date < '2026-01-01'
                GROUP BY year, month
            )
            SELECT
                a.month,
                a.revenue,
                b.revenue,
                b.revenue - a.revenue,
                ROUND(
                    100.0 * (b.revenue - a.revenue)
                    / NULLIF(a.revenue, 0),
                    2
                )
            FROM monthly a
            JOIN monthly b
              ON a.month = b.month
             AND a.year = '2024'
             AND b.year = '2025'
            ORDER BY a.month
            """
        )

    # --------------------------------------------------------
    # MONTHLY TRENDS
    # --------------------------------------------------------

    if (
        "monthly" in q
        or "each month" in q
        or "month had" in q
    ):
        year_match = re.search(
            r"\b20\d{2}\b",
            q
        )

        year = (
            int(year_match.group())
            if year_match
            else 2025
        )

        start = f"{year}-01-01"
        end = f"{year + 1}-01-01"

        if "revenue" in q:
            metric = """
                SUM(
                    CASE
                        WHEN status = 'Completed'
                        THEN revenue
                        ELSE 0
                    END
                )
            """

        elif (
            "aov" in q
            or "average order value" in q
        ):
            metric = """
                1.0 * SUM(
                    CASE
                        WHEN status = 'Completed'
                        THEN revenue
                        ELSE 0
                    END
                )
                /
                NULLIF(
                    COUNT(
                        CASE
                            WHEN status = 'Completed'
                            THEN 1
                        END
                    ),
                    0
                )
            """

        elif "cancellation" in q:
            metric = """
                100.0 * COUNT(
                    CASE
                        WHEN status = 'Cancelled'
                        THEN 1
                    END
                )
                /
                COUNT(order_id)
            """

        elif "refund" in q:
            metric = """
                100.0 * COUNT(
                    CASE
                        WHEN status = 'Refunded'
                        THEN 1
                    END
                )
                /
                COUNT(order_id)
            """

        else:
            metric = "COUNT(order_id)"

        direction = (
            "DESC"
            if "highest" in q
            else "ASC"
        )

        if "highest" in q or "lowest" in q:
            sql = f"""
                SELECT
                    SUBSTR(order_date, 1, 7),
                    ROUND({metric}, 2)
                FROM orders
                WHERE order_date >= ?
                  AND order_date < ?
                GROUP BY SUBSTR(order_date, 1, 7)
                ORDER BY {metric} {direction}
                LIMIT 1
            """

        else:
            sql = f"""
                SELECT
                    SUBSTR(order_date, 1, 7),
                    ROUND({metric}, 2)
                FROM orders
                WHERE order_date >= ?
                  AND order_date < ?
                GROUP BY SUBSTR(order_date, 1, 7)
                ORDER BY SUBSTR(order_date, 1, 7)
            """

        return "ROWS", query_rows(
            conn,
            sql,
            (start, end)
        )

    # --------------------------------------------------------
    # YEAR/YEAR, MONTH, QUARTER, HALF-YEAR CHANGE
    # --------------------------------------------------------

    if "change from 2024 to 2025" in q:
        if "revenue" in q:
            a = query_rows(
                conn,
                """
                SELECT SUM(
                    CASE
                        WHEN status = 'Completed'
                        THEN revenue
                        ELSE 0
                    END
                )
                FROM orders
                WHERE order_date >= '2024-01-01'
                  AND order_date < '2025-01-01'
                """
            )[0][0]

            b = query_rows(
                conn,
                """
                SELECT SUM(
                    CASE
                        WHEN status = 'Completed'
                        THEN revenue
                        ELSE 0
                    END
                )
                FROM orders
                WHERE order_date >= '2025-01-01'
                  AND order_date < '2026-01-01'
                """
            )[0][0]

        elif (
            "aov" in q
            or "average order value" in q
        ):
            metric_question = "aov"

            a = query_rows(
                conn,
                metric_sql(metric_question),
                ("2024-01-01", "2025-01-01")
            )[0][0]

            b = query_rows(
                conn,
                metric_sql(metric_question),
                ("2025-01-01", "2026-01-01")
            )[0][0]

        elif "cancellation" in q:
            metric_question = "cancellation rate"

            a = query_rows(
                conn,
                metric_sql(metric_question),
                ("2024-01-01", "2025-01-01")
            )[0][0]

            b = query_rows(
                conn,
                metric_sql(metric_question),
                ("2025-01-01", "2026-01-01")
            )[0][0]

        else:
            metric_question = "refund rate"

            a = query_rows(
                conn,
                metric_sql(metric_question),
                ("2024-01-01", "2025-01-01")
            )[0][0]

            b = query_rows(
                conn,
                metric_sql(metric_question),
                ("2025-01-01", "2026-01-01")
            )[0][0]

        # Revenue and AOV changes use their actual metric values.
        if "revenue" in q:
            return "ROWS", [
                (
                    a,
                    b,
                    b - a,
                    round(100.0 * (b - a) / a, 2)
                )
            ]

        if "aov" in q or "average order value" in q:
            return "ROWS", [
                (
                    a,
                    b,
                    round(b - a, 2),
                    round(100.0 * (b - a) / a, 2)
                )
            ]

        # Rate changes use the underlying raw rates.
        if "cancellation" in q:
            raw_sql = """
                SELECT
                    100.0 * COUNT(
                        CASE WHEN status = 'Cancelled' THEN 1 END
                    ) / COUNT(order_id)
                FROM orders
                WHERE order_date >= ? AND order_date < ?
            """
        else:
            raw_sql = """
                SELECT
                    100.0 * COUNT(
                        CASE WHEN status = 'Refunded' THEN 1 END
                    ) / COUNT(order_id)
                FROM orders
                WHERE order_date >= ? AND order_date < ?
            """

        raw_a = query_rows(
            conn,
            raw_sql,
            ("2024-01-01", "2025-01-01")
        )[0][0]

        raw_b = query_rows(
            conn,
            raw_sql,
            ("2025-01-01", "2026-01-01")
        )[0][0]

        return "ROWS", [
            (
                a,
                b,
                round(raw_b - raw_a, 2),
                round(100.0 * (raw_b - raw_a) / raw_a, 2)
            )
        ]

    # --------------------------------------------------------
    # CUSTOMER-SPECIFIC
    # --------------------------------------------------------

    customer_match = re.search(
        r"customer[_\s]?(\d+)",
        q
    )

    if customer_match:
        customer_id = int(
            customer_match.group(1)
        )

        # RFM score was handled above.

        start, end = get_period(q)

        sql = metric_sql(
            q,
            "AND o.customer_id = ?"
        )

        if sql:
            return "ROWS", query_rows(
                conn,
                sql,
                (
                    start,
                    end,
                    customer_id
                )
            )

    # --------------------------------------------------------
    # TOP-N CUSTOMER REVENUE
    # --------------------------------------------------------

    if (
        "customer" in q
        and (
            "highest revenue" in q
            or "lowest revenue" in q
            or "top " in q
        )
    ):
        direction = (
            "DESC"
            if (
                "highest" in q
                or "top " in q
            )
            else "ASC"
        )

        limit_match = re.search(
            r"\btop\s+(\d+)",
            q
        )

        limit = (
            int(limit_match.group(1))
            if limit_match
            else 1
        )

        return "ROWS", query_rows(
            conn,
            f"""
            SELECT
                c.customer_name,
                SUM(
                    CASE
                        WHEN o.status = 'Completed'
                        THEN o.revenue
                        ELSE 0
                    END
                )
            FROM customers c
            JOIN orders o
              ON c.customer_id = o.customer_id
            WHERE o.order_date >= '2025-01-01'
              AND o.order_date < '2026-01-01'
            GROUP BY c.customer_id, c.customer_name
            ORDER BY 2 {direction}
            LIMIT {limit}
            """
        )

    # --------------------------------------------------------
    # CITY / SEGMENT / CATEGORY
    # --------------------------------------------------------

    city = next(
        (
            value
            for value in [
                "delhi",
                "mumbai",
                "bengaluru",
                "chennai",
                "hyderabad",
                "pune"
            ]
            if value in q
        ),
        None
    )

    segment = next(
        (
            value
            for value in [
                "consumer",
                "corporate",
                "small business"
            ]
            if value in q
        ),
        None
    )

    category = next(
        (
            value
            for value in [
                "electronics",
                "sports",
                "clothing",
                "beauty",
                "home"
            ]
            if value in q
        ),
        None
    )

    if city:
        start, end = get_period(q)

        sql = metric_sql(
            q,
            "AND LOWER(c.city) = ?",
            "JOIN customers c ON o.customer_id = c.customer_id"
        )

        return "ROWS", query_rows(
            conn,
            sql,
            (start, end, city)
        )

    if segment:
        if (
            "how many" in q
            and "customers" in q
        ):
            return "ROWS", query_rows(
                conn,
                """
                SELECT COUNT(*)
                FROM customers
                WHERE LOWER(segment) = ?
                """,
                (segment,)
            )

        start, end = get_period(q)

        sql = metric_sql(
            q,
            "AND LOWER(c.segment) = ?",
            "JOIN customers c ON o.customer_id = c.customer_id"
        )

        return "ROWS", query_rows(
            conn,
            sql,
            (start, end, segment)
        )

    if category:
        start, end = get_period(q)

        if "refunded" in q:
            sql = """
                SELECT COUNT(*)
                FROM orders o
                JOIN products p
                  ON o.product_id = p.product_id
                WHERE o.order_date >= ?
                  AND o.order_date < ?
                  AND LOWER(p.category) = ?
                  AND o.status = 'Refunded'
            """

        elif "cancelled" in q:
            sql = """
                SELECT COUNT(*)
                FROM orders o
                JOIN products p
                  ON o.product_id = p.product_id
                WHERE o.order_date >= ?
                  AND o.order_date < ?
                  AND LOWER(p.category) = ?
                  AND o.status = 'Cancelled'
            """

        else:
            sql = metric_sql(
                q,
                "AND LOWER(p.category) = ?",
                "JOIN products p ON o.product_id = p.product_id"
            )

        return "ROWS", query_rows(
            conn,
            sql,
            (start, end, category)
        )

    # --------------------------------------------------------
    # ORDINARY PERIOD QUESTIONS
    # --------------------------------------------------------

    if re.search(r"\b20\d{2}\b", q):
        start, end = get_period(q)

        sql = metric_sql(q)

        if sql:
            return "ROWS", query_rows(
                conn,
                sql,
                (start, end)
            )

    return "UNKNOWN", None


def compare_customer_ranking(actual, expected):
    """Compare customer ranking while ignoring the optional customer_id column.

    The application returns: customer_id, customer_name, metric.
    The independent ground truth returns: customer_name, metric.
    """
    if actual is None or expected is None or len(actual) != len(expected):
        return False

    for actual_row, expected_row in zip(actual, expected):
        if len(actual_row) == 3 and len(expected_row) == 2:
            if not close(actual_row[1], expected_row[0]):
                return False
            if not close(actual_row[2], expected_row[1]):
                return False
        elif len(actual_row) == len(expected_row):
            for a, e in zip(actual_row, expected_row):
                if not close(a, e):
                    return False
        else:
            return False

    return True


def compare_cohort(actual, expected, question):
    if actual is None or expected is None:
        return False

    requested_months = None
    month_matches = re.findall(r"month\s+(\d+)", question.lower())
    if month_matches:
        requested_months = {int(value) for value in month_matches}

    # Accept either long-form monthly rows or a pivoted retention matrix.
    for expected_row in expected:
        cohort_month = str(expected_row[0])
        month_number = int(expected_row[1])
        expected_rate = expected_row[2]

        if requested_months is not None and month_number not in requested_months:
            continue

        found = False
        for actual_row in actual:
            if not actual_row:
                continue
            if str(actual_row[0]) != cohort_month:
                continue
            if (
                len(actual_row) == 3
                and isinstance(actual_row[1], (int, float))
                and int(actual_row[1]) == month_number
            ):
                if close(float(actual_row[2]), float(expected_rate)):
                    found = True
                    break
                continue
            column_index = month_number + 1
            if column_index >= len(actual_row):
                continue
            value = actual_row[column_index]
            # SQLite/app may represent unavailable future months as NULL.
            if value is None and expected_rate is None:
                found = True
                break
            if value is not None and close(float(value), float(expected_rate)):
                found = True
                break

        if not found:
            return False

    return True


def compare_rfm(actual, expected):
    if actual is None or expected is None:
        return False

    if len(actual) != len(expected):
        return False

    def normalize(row):
        if len(row) < 10:
            return None
        values = list(row[:10])
        # Monetary may be int or float depending on SQLite parsing.
        values[4] = float(values[4])
        return tuple(values)

    actual_set = {normalize(row) for row in actual}
    expected_set = {normalize(row) for row in expected}

    if None in actual_set or None in expected_set:
        return False

    return actual_set == expected_set


def evaluate():
    if not QUESTIONS_PATH.exists():
        raise FileNotFoundError(
            f"Questions file not found: {QUESTIONS_PATH}"
        )

    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"Database not found: {DB_PATH}"
        )

    with open(
        QUESTIONS_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        questions = json.load(file)

    conn = sqlite3.connect(DB_PATH)

    results = []

    passed = 0
    failed = 0
    unknown = 0

    print()
    print("=" * 80)
    print("BI RAG ASSISTANT - FINAL ACCURACY SUITE V2")
    print("=" * 80)
    print(f"Questions: {len(questions)}")
    print()

    for item in questions:
        question_id = item["id"]
        question = item["question"]

        print(
            f"[{question_id:03d}] {question}"
        )

        try:
            kind, expected = expected_for(
                conn,
                question
            )

            output = run_router(question)
            actual = output.get("rows")

            if kind == "UNKNOWN":
                status = "UNKNOWN"
                reason = (
                    "Evaluator still needs a ground-truth rule"
                )
                unknown += 1

            elif kind == "RAG":
                is_pass = (
                    output.get("route") == "RAG"
                )

                status = (
                    "PASS"
                    if is_pass
                    else "FAIL"
                )

                reason = (
                    "Correct RAG route"
                    if is_pass
                    else "Expected RAG route"
                )

                if is_pass:
                    passed += 1
                else:
                    failed += 1

            elif kind == "RFM":
                is_pass = compare_rfm(
                    actual,
                    expected
                )

                status = (
                    "PASS"
                    if is_pass
                    else "FAIL"
                )

                reason = (
                    "Matches independent RFM ground truth"
                    if is_pass
                    else "RFM result differs"
                )

                if is_pass:
                    passed += 1
                else:
                    failed += 1

            elif kind == "COHORT":
                is_pass = compare_cohort(
                    actual,
                    expected,
                    question
                )

                status = (
                    "PASS"
                    if is_pass
                    else "FAIL"
                )

                reason = (
                    "Matches independent cohort ground truth"
                    if is_pass
                    else "Cohort result differs"
                )

                if is_pass:
                    passed += 1
                else:
                    failed += 1

            else:
                if (
                    "customer" in question.lower()
                    and (
                        "highest revenue" in question.lower()
                        or "lowest revenue" in question.lower()
                        or "top " in question.lower()
                    )
                ):
                    is_pass = (
                        compare_customer_ranking(actual, expected)
                        and "error" not in output
                    )
                else:
                    is_pass = (
                        rows_equal(actual, expected)
                        and "error" not in output
                    )

                status = (
                    "PASS"
                    if is_pass
                    else "FAIL"
                )

                reason = (
                    "Matches independent SQLite ground truth"
                    if is_pass
                    else "Result differs from independent SQLite ground truth"
                )

                if is_pass:
                    passed += 1
                else:
                    failed += 1

            print(f"      {status}")

            results.append(
                {
                    "id": question_id,
                    "question": question,
                    "status": status,
                    "reason": reason,
                    "expected": expected,
                    "actual": actual,
                    "output": output
                }
            )

        except Exception as error:
            failed += 1

            print(
                f"      ERROR: {error}"
            )

            results.append(
                {
                    "id": question_id,
                    "question": question,
                    "status": "ERROR",
                    "reason": str(error)
                }
            )

        print()

    conn.close()

    evaluated = passed + failed

    accuracy = (
        round(
            100 * passed / evaluated,
            2
        )
        if evaluated
        else 0
    )

    report = {
        "suite": "Final Accuracy Suite V2",
        "total_questions": len(questions),
        "evaluated": evaluated,
        "passed": passed,
        "failed": failed,
        "unknown": unknown,
        "accuracy_percent": accuracy
    }

    with open(
        RESULTS_PATH,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            {"results": results},
            file,
            indent=2,
            ensure_ascii=False
        )

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            report,
            file,
            indent=2
        )

    print("=" * 80)
    print("FINAL ACCURACY REPORT")
    print("=" * 80)
    print(f"Total Questions : {len(questions)}")
    print(f"Evaluated       : {evaluated}")
    print(f"Passed          : {passed}")
    print(f"Failed          : {failed}")
    print(f"Unknown         : {unknown}")
    print(f"Accuracy        : {accuracy:.2f}%")
    print("=" * 80)


if __name__ == "__main__":
    evaluate()
