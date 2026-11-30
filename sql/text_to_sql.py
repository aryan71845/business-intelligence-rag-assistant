import json
import os
import re
import sqlite3
import sys
import requests
import time
from datetime import date
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "business.db"
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "llama3.2:3b"
CURRENCY_SYMBOL = os.getenv("BUSINESS_CURRENCY_SYMBOL", "₹")

MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4,
    "may": 5, "june": 6, "july": 7, "august": 8,
    "september": 9, "october": 10, "november": 11, "december": 12
}

REVENUE_WORDS = (
    "revenue",
    "sales",
    "earnings",
    "income",
    "money",
    "earned",
    "earn",
    "generated",
    "generate",
    "made"
)
RANK_HIGH = ("highest", "maximum", "max", "most", "greatest", "top")
RANK_LOW = ("lowest", "minimum", "min", "least", "smallest", "fewest")

def year_from(q):
    current_year = date.today().year
    if any(term in q for term in ("last year", "previous year", "prior year")):
        return current_year - 1
    if any(term in q for term in ("this year", "current year", "year to date", "ytd")):
        return current_year

    m = re.search(r"\b(20\d{2})\b", q)
    return int(m.group(1)) if m else None


def data_year_bounds():
    con = sqlite3.connect(
        f"{DB_PATH.as_uri()}?mode=ro",
        uri=True
    )
    try:
        start, end = con.execute(
            "SELECT MIN(order_date), MAX(order_date) FROM orders"
        ).fetchone()
    finally:
        con.close()
    if not start or not end:
        return None, None
    return int(start[:4]), int(end[:4])


def dimension_values(dimension, catalog=None, database_path=None):
    if catalog is None:
        allowed = {
            "city": ("customers", "city"),
            "category": ("products", "category"),
            "segment": ("customers", "segment"),
        }

        if dimension not in allowed:
            raise ValueError("Unsupported business dimension.")

        table, column = allowed[dimension]
        db_path = DB_PATH

    else:
        dimensions = catalog.get("dimensions", {})
        definition = dimensions.get(dimension)

        if not isinstance(definition, dict):
            raise ValueError("Unsupported dataset dimension.")

        # Transformed dimensions are not ordinary categorical values.
        if definition.get("transform") is not None:
            raise ValueError("Transformed dimensions are not supported.")

        table = definition.get("table")
        column = definition.get("column")

        table_definition = catalog.get("tables", {}).get(table, {})
        if column not in table_definition.get("columns", {}):
            raise ValueError("Invalid dimension definition.")

        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table):
            raise ValueError("Invalid dimension table.")

        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", column):
            raise ValueError("Invalid dimension column.")

        if database_path is not None:
            db_path = Path(database_path)
        else:
            database_file = catalog.get("database", {}).get("file")

            if not database_file:
                raise ValueError("Dataset database path is missing.")

            db_path = Path(database_file)

            if not db_path.is_absolute():
                db_path = Path(__file__).resolve().parent.parent / db_path

    db_path = db_path.resolve()

    con = sqlite3.connect(
        f"{db_path.as_uri()}?mode=ro",
        uri=True
    )

    try:
        rows = con.execute(
            f"SELECT DISTINCT LOWER(TRIM({column})) FROM {table} "
            f"WHERE {column} IS NOT NULL AND TRIM({column}) <> ''"
        ).fetchall()
    finally:
        con.close()

    return sorted(row[0] for row in rows)


def sql_literal(value):
    """Quote a trusted dimension value for the generated read-only SQL."""
    return "'" + str(value).replace("'", "''") + "'"

def inline_sql_params(sql, params):
    params_iter = iter(params)
    return re.sub(
        r"\?",
        lambda _: sql_literal(next(params_iter)),
        sql
    )


def month_from(q):
    for name, number in MONTHS.items():
        if re.search(rf"\b{name}\b", q):
            return name, number
    return None, None


def date_filter(year=None, month=None, prefix="o.", params=None):
    if params is None:
        params = []

    if year and month:
        start = f"{year:04d}-{month:02d}-01"

        if month == 12:
            end = f"{year + 1:04d}-01-01"
        else:
            end = f"{year:04d}-{month + 1:02d}-01"

        params.extend([start, end])
        return (
            f"{prefix}order_date >= ? "
            f"AND {prefix}order_date < ?"
        )

    if year:
        start = f"{year:04d}-01-01"
        end = f"{year + 1:04d}-01-01"

        params.extend([start, end])
        return (
            f"{prefix}order_date >= ? "
            f"AND {prefix}order_date < ?"
        )

    return ""


def quarter_filter(q, prefix="o.", params=None):
    if params is None:
        params = []

    y = year_from(q)

    if not y:
        return ""

    quarter_match = re.search(r"\bq([1-4])\b", q)

    natural_quarters = {
        "first quarter": 1,
        "second quarter": 2,
        "third quarter": 3,
        "fourth quarter": 4
    }

    if quarter_match:
        quarter = int(quarter_match.group(1))
    else:
        quarter = None

        for phrase, number in natural_quarters.items():
            if phrase in q:
                quarter = number
                break

    if quarter is None:
        return ""

    start_month = (quarter - 1) * 3 + 1

    if quarter == 4:
        end_year = y + 1
        end_month = 1
    else:
        end_year = y
        end_month = start_month + 3

    start = f"{y:04d}-{start_month:02d}-01"
    end = f"{end_year:04d}-{end_month:02d}-01"

    params.extend([start, end])

    return (
        f"{prefix}order_date >= ? "
        f"AND {prefix}order_date < ?"
    )


def range_filter(q, prefix="o.", params=None):
    if params is None:
        params = []

    y = year_from(q)

    if not y:
        return ""

    if "first half" in q:
        start = f"{y:04d}-01-01"
        end = f"{y:04d}-07-01"

    elif "second half" in q:
        start = f"{y:04d}-07-01"
        end = f"{y + 1:04d}-01-01"

    else:
        month_matches = []

        for name, number in MONTHS.items():
            if re.search(rf"\b{name}\b", q):
                month_matches.append((number, name))

        if len(month_matches) < 2:
            return ""

        month_matches.sort()

        start_month = month_matches[0][0]
        end_month = month_matches[1][0]

        if end_month == 12:
            end_year = y + 1
            next_month = 1
        else:
            end_year = y
            next_month = end_month + 1

        start = f"{y:04d}-{start_month:02d}-01"
        end = f"{end_year:04d}-{next_month:02d}-01"

    params.extend([start, end])

    return (
        f"{prefix}order_date >= ? "
        f"AND {prefix}order_date < ?"
    )
    return ""


def time_filter(q, params=None):
    if params is None:
        params = []

    quarter = quarter_filter(q, params=params)

    if quarter:
        return quarter

    date_range = range_filter(q, params=params)

    if date_range:
        return date_range

    y = year_from(q)
    _, m = month_from(q)

    return date_filter(y, m, params=params)


def is_performance(q):
    return "performance" in q


def has_revenue(q):
    return any(w in q for w in REVENUE_WORDS)


def is_aov(q):
    return "aov" in q or "average order value" in q


def is_rate(q):
    return "rate" in q


def is_orders(q):
    if has_revenue(q):
        return False

    if "money" in q and ("make" in q or "made" in q):
        return False

    return (
        "order" in q
        or "orders" in q
        or "order count" in q
        or "how many order" in q
    )


def is_completed_orders(q):
    if has_revenue(q):
        return False

    return (
        "completed order" in q
        or "orders were completed" in q
        or "orders completed" in q
        or ("completed" in q and "orders" in q)
    )


def is_cancelled_orders(q):
    return (
        "cancelled order" in q
        or "orders were cancelled" in q
        or "orders cancelled" in q
    )


def is_refunded_orders(q):
    return (
        "refunded order" in q
        or "orders were refunded" in q
        or "orders refunded" in q
        or ("refunded" in q and "orders" in q)
    )


def ranking_direction(q):
    if any(re.search(rf"\b{re.escape(w)}\b", q) for w in RANK_HIGH):
        return "DESC"
    if any(re.search(rf"\b{re.escape(w)}\b", q) for w in RANK_LOW):
        return "ASC"
    return None

def ranking_limit(q):
    match = re.search(
        r"\b(?:top|bottom|highest|lowest|most|least|fewest)\s+(\d+)\b",
        q
    )

    if match:
        return f"LIMIT {int(match.group(1))}"

    return "LIMIT 1"

def anomaly_limit(q):
    match = re.search(
        r"\b(?:top|bottom|highest|most)\s+(\d+)\b.*\b(?:anomal|unusual|outlier)",
        q
    )

    if match:
        return f"LIMIT {int(match.group(1))}"

    return ""


def has_dimension(q, dimension, catalog=None):
    """Detect a requested grouping/filter dimension generically.

    When a catalog is supplied, its ordinary dimension values are used for
    value-based detection. The no-catalog form retains built-in callers that
    rely on Retail Sales dimension values.
    """
    question = str(q).lower()
    definition = (catalog or {}).get("dimensions", {}).get(dimension, {})
    transform = definition.get("transform") if isinstance(definition, dict) else None
    temporal = transform or dimension
    if temporal == "year_month":
        temporal = "month"

    if temporal == "month":
        return bool(
            re.search(r"\bmonths?\b|\bmonthly\b|\banomal", question)
            or "each month" in question
            or "per month" in question
            or "by month" in question
        )
    if temporal == "year":
        return bool(
            re.search(r"\byears?\b|\byearly\b|\bannual(?:ly)?\b|\b20\d{2}\b", question)
        )
    if temporal == "quarter":
        return bool(
            re.search(r"\bquarters?\b|\bquarterly\b|\bq[1-4]\b", question)
        )

    label = dimension.replace("_", " ").lower()
    escaped_label = re.escape(label)
    if re.search(rf"(?<![a-z0-9]){escaped_label}(?![a-z0-9])", question):
        return True
    if " " not in label and re.search(
        rf"(?<![a-z0-9]){escaped_label}s(?![a-z0-9])", question
    ):
        return True

    try:
        values = dimension_values(
            dimension,
            catalog=catalog,
        ) if catalog is not None else dimension_values(dimension)
    except ValueError:
        return False

    return any(
        re.search(
            rf"(?<![a-z0-9]){re.escape(str(value).lower())}(?![a-z0-9])",
            question,
        )
        for value in values
    )


def revenue_expr():
    return "SUM(CASE WHEN o.status = 'Completed' THEN o.revenue ELSE 0 END)"


def cohort_retention_sql(question):
    requested_months = [
        int(value)
        for value in re.findall(r"\bmonth\s*(\d+)\b", question)
    ]
    # Retention matrices default to a standard 12-month window. A question
    # that names Month 0, Month 1, etc. narrows that window to its last month.
    month_limit = max(requested_months) if requested_months else 12
    return f"""
WITH RECURSIVE first_orders AS (
    SELECT customer_id, MIN(order_date) AS first_order_date
    FROM orders
    GROUP BY customer_id
),
cohort_sizes AS (
    SELECT SUBSTR(first_order_date, 1, 7) AS cohort_month,
           COUNT(*) AS cohort_customers
    FROM first_orders
    GROUP BY SUBSTR(first_order_date, 1, 7)
),
customer_activity AS (
    SELECT DISTINCT
        o.customer_id,
        SUBSTR(f.first_order_date, 1, 7) AS cohort_month,
        SUBSTR(o.order_date, 1, 7) AS activity_month
    FROM orders o
    JOIN first_orders f ON o.customer_id = f.customer_id
),
calendar AS (
    SELECT cohort_month, cohort_customers, cohort_month AS activity_month,
           0 AS month_number
    FROM cohort_sizes
    UNION ALL
    SELECT cohort_month, cohort_customers,
           STRFTIME('%Y-%m', activity_month || '-01', '+1 month'),
           month_number + 1
    FROM calendar
    WHERE month_number < {month_limit}
      AND activity_month < (
          SELECT SUBSTR(MAX(order_date), 1, 7) FROM orders
      )
),
cohort_activity AS (
    SELECT
        calendar.cohort_month,
        calendar.month_number,
        calendar.cohort_customers,
        COUNT(DISTINCT activity.customer_id) AS active_customers
    FROM calendar
    LEFT JOIN customer_activity AS activity
      ON activity.cohort_month = calendar.cohort_month
     AND activity.activity_month = calendar.activity_month
    GROUP BY calendar.cohort_month, calendar.month_number,
             calendar.cohort_customers
)
SELECT
    cohort_month,
    month_number,
    ROUND(100.0 * active_customers / NULLIF(cohort_customers, 0), 2)
        AS retention_rate
FROM cohort_activity
ORDER BY cohort_month, month_number
""".strip()


def _build_known_sql_template(question, params=None):
    if params is None:
        params = []

    q = question.lower().strip()
    # Compare revenue across city, year and quarter combinations.
    if has_revenue(q) and any(
        term in q for term in ("compare", "comparison", "compared", "versus", " vs ", " and ")
    ):
        cities = sorted(dimension_values("city"), key=len, reverse=True)
        city_periods = []

        for city in cities:
            pattern = (
                rf"\b{re.escape(city)}\b\s+"
                rf"(?:in\s+|for\s+|during\s+)?"
                rf"(?:q([1-4])\s+)?(20\d{{2}})\b"
            )

            for match in re.finditer(pattern, q):
                quarter = int(match.group(1)) if match.group(1) else None
                year_value = int(match.group(2))
                city_periods.append((city, year_value, quarter))

        city_periods.sort(key=lambda item: q.find(item[0]))

        # If both cities share one year and quarter.
        if len(city_periods) < 2:
            mentioned_cities = [
                city for city in cities
                if re.search(rf"\b{re.escape(city)}\b", q)
            ]
            years = explicit_years(q)
            quarter_match = re.search(r"\bq([1-4])\b", q)
            shared_quarter = (
                int(quarter_match.group(1)) if quarter_match else None
            )

            if len(mentioned_cities) == 2 and len(years) == 1:
                city_periods = [
                    (city, years[0], shared_quarter)
                    for city in mentioned_cities
                ]

        if len(city_periods) == 2:
            queries = []

            for city, year_value, quarter in city_periods:
                if quarter:
                    start_month = (quarter - 1) * 3 + 1
                    end_month = start_month + 3

                    if end_month == 13:
                        end_year = year_value + 1
                        end_month = 1
                    else:
                        end_year = year_value

                    date_condition = (
                        f"o.order_date >= '{year_value}-{start_month:02d}-01' "
                        f"AND o.order_date < '{end_year}-{end_month:02d}-01'"
                    )
                else:
                    date_condition = (
                        f"o.order_date >= '{year_value}-01-01' "
                        f"AND o.order_date < '{year_value + 1}-01-01'"
                    )
                params.append(city)
                queries.append(f"""
SELECT
    '{city.title()}' AS city,
    '{year_value}' AS year,
    {f"'Q{quarter}'" if quarter else "NULL"} AS quarter,
    {revenue_expr()} AS completed_revenue
FROM orders o
JOIN customers c ON o.customer_id = c.customer_id
WHERE LOWER(c.city) = ?
  AND {date_condition}
""".strip())

            return "\nUNION ALL\n".join(queries)
    year = year_from(q)
    month_name, month = month_from(q)
    filt = time_filter(q, [])
    direction = ranking_direction(q)
    rank_limit = ranking_limit(q)
    if "cohort" in q and ("retention" in q or "retained" in q):
        return cohort_retention_sql(q)
    segments = dimension_values("segment")

    segment = next(
        (name for name in segments if name in q),
        None
    )
    # Data date range
    if (
        "date range" in q
        or "data range" in q
    ):
        return """
SELECT
    MIN(order_date) AS start_date,
    MAX(order_date) AS end_date
FROM orders
""".strip()

    # Customer count for a specific segment and period
    if "customer" in q and "how many" in q and segment:
        where_parts = []

        if filt:
            where_parts.append(filt)

        where_parts.append("LOWER(c.segment) = ?")
        params.append(segment)

        return f"""
SELECT
    COUNT(DISTINCT c.customer_id) AS customer_count
FROM customers c
JOIN orders o
    ON c.customer_id = o.customer_id
WHERE {" AND ".join(where_parts)}
""".strip()
        # Customer performance
    if (
        "performance" in q
        and ("customer" in q or "customers" in q)
    ):
        customer_match = re.search(
            r"customer[_\s]?(\d+)",
            q
        )

        if customer_match:
            customer_id = int(customer_match.group(1))
            where_parts = []

            if filt:
                where_parts.append(filt)

            where_parts.append("o.customer_id = ?")
            params.append(customer_id)

            where = "WHERE " + " AND ".join(where_parts)

            return f"""
SELECT
    c.customer_id,
    c.customer_name,
    {revenue_expr()} AS completed_revenue,
    COUNT(o.order_id) AS total_orders,
    COUNT(
        CASE WHEN o.status = 'Completed' THEN 1 END
    ) AS completed_orders,
    ROUND(
        100.0 * COUNT(
            CASE WHEN o.status = 'Cancelled' THEN 1 END
        ) / COUNT(o.order_id),
        2
    ) AS cancellation_rate,
    ROUND(
        100.0 * COUNT(
            CASE WHEN o.status = 'Refunded' THEN 1 END
        ) / COUNT(o.order_id),
        2
    ) AS refund_rate,
    ROUND(
        1.0 * {revenue_expr()}
        / NULLIF(
            COUNT(
                CASE WHEN o.status = 'Completed' THEN 1 END
            ),
            0
        ),
        2
    ) AS average_order_value
FROM orders o
JOIN customers c
    ON o.customer_id = c.customer_id
{where}
GROUP BY c.customer_id, c.customer_name
""".strip()

    # Customer-specific metric analysis
    customer_match = re.search(
        r"customer[_\s]?(\d+)",
        q
    )

    if customer_match and (
        "customer" in q or "customers" in q
    ):
        customer_id = int(customer_match.group(1))
        where_parts = []

        if filt:
            where_parts.append(filt)

        where_parts.append("o.customer_id = ?")
        params.append(customer_id)

        where = "WHERE " + " AND ".join(where_parts)

        # Customer revenue
        if has_revenue(q):
            return f"""
SELECT
    {revenue_expr()} AS completed_revenue
FROM orders o
{where}
""".strip()

        # Customer AOV
        if is_aov(q):
            return f"""
SELECT
    ROUND(
        1.0 * {revenue_expr()}
        / NULLIF(
            COUNT(
                CASE WHEN o.status = 'Completed' THEN 1 END
            ),
            0
        ),
        2
    ) AS average_order_value
FROM orders o
{where}
""".strip()

        # Customer cancellation rate
        if (
            "cancellation rate" in q
            or "cancellation percentage" in q
            or "cancel rate" in q
        ):
            return f"""
SELECT
    ROUND(
        100.0 * COUNT(
            CASE WHEN o.status = 'Cancelled' THEN 1 END
        ) / NULLIF(COUNT(o.order_id), 0),
        2
    ) AS cancellation_rate
FROM orders o
{where}
""".strip()

        # Customer refund rate
        if (
            "refund rate" in q
            or "refund percentage" in q
            or "refund percent" in q
        ):
            return f"""
SELECT
    ROUND(
        100.0 * COUNT(
            CASE WHEN o.status = 'Refunded' THEN 1 END
        ) / NULLIF(COUNT(o.order_id), 0),
        2
    ) AS refund_rate
FROM orders o
{where}
""".strip()

        # Customer orders
        if is_orders(q):
            return f"""
SELECT
    COUNT(o.order_id) AS total_orders
FROM orders o
{where}
""".strip()
    # AOV anomaly detection
    if (
        is_aov(q)
        and (
            "anomal" in q
            or "unusual" in q
            or "outlier" in q
        )
        and has_dimension(q, "month")
    ):
        where = f"WHERE {filt}" if filt else ""
        limit_clause = anomaly_limit(q)

        return f"""
WITH monthly_aov AS (
    SELECT
        SUBSTR(o.order_date, 1, 7) AS month,
        ROUND(
            1.0 * {revenue_expr()}
            / NULLIF(
                COUNT(
                    CASE
                        WHEN o.status = 'Completed'
                        THEN 1
                    END
                ),
                0
            ),
            2
        ) AS average_order_value
    FROM orders o
    {where}
    GROUP BY SUBSTR(o.order_date, 1, 7)
),
stats AS (
    SELECT
        AVG(average_order_value) AS mean_aov
    FROM monthly_aov
)
SELECT
    m.month,
    m.average_order_value,
    ROUND(
        m.average_order_value - s.mean_aov,
        2
    ) AS deviation_from_mean,
    CASE
        WHEN m.average_order_value > s.mean_aov
            THEN 'High'
        WHEN m.average_order_value < s.mean_aov
            THEN 'Low'
        ELSE 'Normal'
    END AS anomaly_type
FROM monthly_aov m
CROSS JOIN stats s
WHERE ABS(m.average_order_value - s.mean_aov)
      >= 1.5 * (
          SELECT AVG(ABS(average_order_value - mean_aov))
          FROM (
              SELECT
                  average_order_value,
                  (SELECT AVG(average_order_value)
                   FROM monthly_aov) AS mean_aov
              FROM monthly_aov
          )
      )
ORDER BY ABS(m.average_order_value - s.mean_aov) DESC
{limit_clause}
""".strip()
    # Cancellation rate anomaly detection
    if (
        (
            "cancellation rate" in q
            or "cancellation percentage" in q
            or "cancel rate" in q
            or "cancellation anomaly" in q
            or "cancellation anomalies" in q
        )
        and (
            "anomal" in q
            or "unusual" in q
            or "outlier" in q
        )
        and has_dimension(q, "month")
    ):
        where = f"WHERE {filt}" if filt else ""
        limit_clause = anomaly_limit(q)

        return f"""
WITH monthly_cancellation AS (
    SELECT
        SUBSTR(o.order_date, 1, 7) AS month,
        ROUND(
            100.0 * COUNT(
                CASE
                    WHEN o.status = 'Cancelled'
                    THEN 1
                END
            ) / NULLIF(COUNT(o.order_id), 0),
            2
        ) AS cancellation_rate
    FROM orders o
    {where}
    GROUP BY SUBSTR(o.order_date, 1, 7)
),
stats AS (
    SELECT
        AVG(cancellation_rate) AS mean_cancellation
    FROM monthly_cancellation
)
SELECT
    m.month,
    m.cancellation_rate,
    ROUND(
        m.cancellation_rate - s.mean_cancellation,
        2
    ) AS deviation_from_mean,
    CASE
        WHEN m.cancellation_rate > s.mean_cancellation
            THEN 'High'
        WHEN m.cancellation_rate < s.mean_cancellation
            THEN 'Low'
        ELSE 'Normal'
    END AS anomaly_type
FROM monthly_cancellation m
CROSS JOIN stats s
WHERE ABS(m.cancellation_rate - s.mean_cancellation)
      >= 1.5 * (
          SELECT AVG(
              ABS(cancellation_rate - mean_cancellation)
          )
          FROM (
              SELECT
                  cancellation_rate,
                  (
                      SELECT AVG(cancellation_rate)
                      FROM monthly_cancellation
                  ) AS mean_cancellation
              FROM monthly_cancellation
          )
      )
ORDER BY ABS(m.cancellation_rate - s.mean_cancellation) DESC
{limit_clause}
""".strip()
    # Refund rate anomaly detection
    if (
        (
            "refund rate" in q
            or "refund percentage" in q
            or "refund percent" in q
            or "refund anomaly" in q
            or "refund anomalies" in q
        )
        and (
            "anomal" in q
            or "unusual" in q
            or "outlier" in q
        )
        and has_dimension(q, "month")
    ):
        where = f"WHERE {filt}" if filt else ""
        limit_clause = anomaly_limit(q)

        return f"""
WITH monthly_refund AS (
    SELECT
        SUBSTR(o.order_date, 1, 7) AS month,
        ROUND(
            100.0 * COUNT(
                CASE
                    WHEN o.status = 'Refunded'
                    THEN 1
                END
            ) / NULLIF(COUNT(o.order_id), 0),
            2
        ) AS refund_rate
    FROM orders o
    {where}
    GROUP BY SUBSTR(o.order_date, 1, 7)
),
stats AS (
    SELECT
        AVG(refund_rate) AS mean_refund
    FROM monthly_refund
)
SELECT
    m.month,
    m.refund_rate,
    ROUND(
        m.refund_rate - s.mean_refund,
        2
    ) AS deviation_from_mean,
    CASE
        WHEN m.refund_rate > s.mean_refund
            THEN 'High'
        WHEN m.refund_rate < s.mean_refund
            THEN 'Low'
        ELSE 'Normal'
    END AS anomaly_type
FROM monthly_refund m
CROSS JOIN stats s
WHERE ABS(m.refund_rate - s.mean_refund)
      >= 1.5 * (
          SELECT AVG(
              ABS(refund_rate - mean_refund)
          )
          FROM (
              SELECT
                  refund_rate,
                  (
                      SELECT AVG(refund_rate)
                      FROM monthly_refund
                  ) AS mean_refund
              FROM monthly_refund
          )
      )
ORDER BY ABS(m.refund_rate - s.mean_refund) DESC
{limit_clause}
""".strip()
    # Revenue anomaly detection
    if (
        has_revenue(q)
        and (
            "anomal" in q
            or "unusual" in q
            or "outlier" in q
        )
        and has_dimension(q, "month")
    ):
        where = f"WHERE {filt}" if filt else ""
        limit_clause = anomaly_limit(q)

        return f"""
WITH monthly_revenue AS (
    SELECT
        SUBSTR(o.order_date, 1, 7) AS month,
        {revenue_expr()} AS completed_revenue
    FROM orders o
    {where}
    GROUP BY SUBSTR(o.order_date, 1, 7)
),
stats AS (
    SELECT
        AVG(completed_revenue) AS mean_revenue
    FROM monthly_revenue
)
SELECT
    m.month,
    m.completed_revenue,
    ROUND(
        m.completed_revenue - s.mean_revenue,
        2
    ) AS deviation_from_mean,
    CASE
        WHEN m.completed_revenue > s.mean_revenue
            THEN 'High'
        WHEN m.completed_revenue < s.mean_revenue
            THEN 'Low'
        ELSE 'Normal'
    END AS anomaly_type
FROM monthly_revenue m
CROSS JOIN stats s
WHERE ABS(m.completed_revenue - s.mean_revenue)
      >= 1.5 * (
          SELECT AVG(ABS(completed_revenue - mean_revenue))
          FROM (
              SELECT
                  completed_revenue,
                  (SELECT AVG(completed_revenue)
                   FROM monthly_revenue) AS mean_revenue
              FROM monthly_revenue
          )
      )
ORDER BY ABS(m.completed_revenue - s.mean_revenue) DESC
{limit_clause}
""".strip()
    # Order-count anomaly detection
    if (
        is_orders(q)
        and (
            "anomal" in q
            or "unusual" in q
            or "outlier" in q
        )
        and has_dimension(q, "month")
    ):
        where = f"WHERE {filt}" if filt else ""
        limit_clause = anomaly_limit(q)
        return f"""
WITH monthly_orders AS (
    SELECT
        SUBSTR(o.order_date, 1, 7) AS month,
        COUNT(o.order_id) AS total_orders
    FROM orders o
    {where}
    GROUP BY SUBSTR(o.order_date, 1, 7)
),
stats AS (
    SELECT
        AVG(total_orders) AS mean_orders
    FROM monthly_orders
)
SELECT
    m.month,
    m.total_orders,
    ROUND(
        m.total_orders - s.mean_orders,
        2
    ) AS deviation_from_mean,
    CASE
        WHEN m.total_orders > s.mean_orders
            THEN 'High'
        WHEN m.total_orders < s.mean_orders
            THEN 'Low'
        ELSE 'Normal'
    END AS anomaly_type
FROM monthly_orders m
CROSS JOIN stats s
WHERE ABS(m.total_orders - s.mean_orders)
      >= 1.5 * (
          SELECT AVG(ABS(total_orders - mean_orders))
          FROM (
              SELECT
                  total_orders,
                  (SELECT AVG(total_orders)
                   FROM monthly_orders) AS mean_orders
              FROM monthly_orders
          )
      )
ORDER BY ABS(m.total_orders - s.mean_orders) DESC
{limit_clause}
""".strip()
    # Cohort customer acquisition / cohort size
    if (
        "cohort" in q
        and (
            "customer" in q
            or "customers" in q
            or "acquired" in q
            or "joined" in q
            or "size" in q
        )
        and (
            "count" in q
            or "how many" in q
            or "number" in q
            or "size" in q
            or "acquired" in q
            or "joined" in q
        )
    ):
        return """
WITH first_orders AS (
    SELECT
        customer_id,
        MIN(order_date) AS first_order_date
    FROM orders
    GROUP BY customer_id
)
SELECT
    SUBSTR(first_order_date, 1, 7) AS cohort_month,
    COUNT(*) AS cohort_customers
FROM first_orders
GROUP BY SUBSTR(first_order_date, 1, 7)
ORDER BY cohort_month
""".strip()
    # Cohort revenue analysis
    if (
        "cohort" in q
        and has_revenue(q)
        and "revenue" in q
    ):
        return """
WITH first_orders AS (
    SELECT
        customer_id,
        MIN(order_date) AS first_order_date
    FROM orders
    GROUP BY customer_id
)
SELECT
    SUBSTR(f.first_order_date, 1, 7) AS cohort_month,
    SUM(
        CASE
            WHEN o.status = 'Completed'
            THEN o.revenue
            ELSE 0
        END
    ) AS cohort_revenue
FROM orders o
JOIN first_orders f
    ON o.customer_id = f.customer_id
GROUP BY SUBSTR(f.first_order_date, 1, 7)
ORDER BY cohort_month
""".strip()
    # Cohort AOV analysis
    if (
        "cohort" in q
        and is_aov(q)
    ):
        return """
WITH first_orders AS (
    SELECT
        customer_id,
        MIN(order_date) AS first_order_date
    FROM orders
    GROUP BY customer_id
)
SELECT
    SUBSTR(f.first_order_date, 1, 7) AS cohort_month,
    ROUND(
        1.0 * SUM(
            CASE
                WHEN o.status = 'Completed'
                THEN o.revenue
                ELSE 0
            END
        )
        / NULLIF(
            COUNT(
                CASE
                    WHEN o.status = 'Completed'
                    THEN 1
                END
            ),
            0
        ),
        2
    ) AS cohort_aov
FROM orders o
JOIN first_orders f
    ON o.customer_id = f.customer_id
GROUP BY SUBSTR(f.first_order_date, 1, 7)
ORDER BY cohort_month
""".strip()
    # Cohort retention matrix
    if (
        "cohort" in q
        and "retention" in q
        and (
            "matrix" in q
            or "month 0" in q
            or "month 1" in q
            or "month 2" in q
            or "month 3" in q
        )
    ):
        return """
WITH first_orders AS (
    SELECT
        customer_id,
        MIN(order_date) AS first_order_date
    FROM orders
    GROUP BY customer_id
),
customer_activity AS (
    SELECT DISTINCT
        o.customer_id,
        SUBSTR(f.first_order_date, 1, 7) AS cohort_month,
        SUBSTR(o.order_date, 1, 7) AS activity_month
    FROM orders o
    JOIN first_orders f
        ON o.customer_id = f.customer_id
),
cohort_sizes AS (
    SELECT
        cohort_month,
        COUNT(DISTINCT customer_id) AS cohort_customers
    FROM customer_activity
    GROUP BY cohort_month
),
cohort_activity AS (
    SELECT
        cohort_month,
        (
            (CAST(SUBSTR(activity_month, 1, 4) AS INTEGER)
            - CAST(SUBSTR(cohort_month, 1, 4) AS INTEGER)) * 12
            + CAST(SUBSTR(activity_month, 6, 2) AS INTEGER)
            - CAST(SUBSTR(cohort_month, 6, 2) AS INTEGER)
        ) AS month_number,
        COUNT(DISTINCT customer_id) AS active_customers
    FROM customer_activity
    WHERE activity_month >= cohort_month
    GROUP BY cohort_month, month_number
)
SELECT
    cohort_month,
    MAX(CASE WHEN month_number = 0 THEN
        ROUND(
            100.0 * active_customers /
            NULLIF(
                (SELECT COUNT(*)
                 FROM first_orders f2
                 WHERE SUBSTR(f2.first_order_date, 1, 7) = cohort_activity.cohort_month),
                0
            ),
            2
        )
    END) AS month_0,
    MAX(CASE WHEN month_number = 1 THEN
        ROUND(
            100.0 * active_customers /
            NULLIF(
                (SELECT COUNT(*)
                 FROM first_orders f2
                 WHERE SUBSTR(f2.first_order_date, 1, 7) = cohort_activity.cohort_month),
                0
            ),
            2
        )
    END) AS month_1,
    MAX(CASE WHEN month_number = 2 THEN
        ROUND(
            100.0 * active_customers /
            NULLIF(
                (SELECT COUNT(*)
                 FROM first_orders f2
                 WHERE SUBSTR(f2.first_order_date, 1, 7) = cohort_activity.cohort_month),
                0
            ),
            2
        )
    END) AS month_2,
    MAX(CASE WHEN month_number = 3 THEN
        ROUND(
            100.0 * active_customers /
            NULLIF(
                (SELECT COUNT(*)
                 FROM first_orders f2
                 WHERE SUBSTR(f2.first_order_date, 1, 7) = cohort_activity.cohort_month),
                0
            ),
            2
        )
    END) AS month_3
FROM cohort_activity
GROUP BY cohort_month
ORDER BY cohort_month
""".strip()
    # Cohort retention analysis
    if "cohort" in q and (
        "retention" in q
        or "retained" in q
    ):
        return """
WITH first_orders AS (
    SELECT
        customer_id,
        MIN(order_date) AS first_order_date
    FROM orders
    GROUP BY customer_id
),
cohort_sizes AS (
    SELECT
        SUBSTR(first_order_date, 1, 7) AS cohort_month,
        COUNT(*) AS cohort_customers
    FROM first_orders
    GROUP BY SUBSTR(first_order_date, 1, 7)
),
customer_activity AS (
    SELECT DISTINCT
        o.customer_id,
        SUBSTR(f.first_order_date, 1, 7) AS cohort_month,
        SUBSTR(o.order_date, 1, 7) AS activity_month
    FROM orders o
    JOIN first_orders f
        ON o.customer_id = f.customer_id
),
cohort_activity AS (
    SELECT
        cohort_month,
        activity_month,
        COUNT(DISTINCT customer_id) AS active_customers
    FROM customer_activity
    WHERE activity_month >= cohort_month
    GROUP BY cohort_month, activity_month
)
SELECT
    ca.cohort_month,
    (
        (CAST(SUBSTR(ca.activity_month, 1, 4) AS INTEGER)
        - CAST(SUBSTR(ca.cohort_month, 1, 4) AS INTEGER)) * 12
        + CAST(SUBSTR(ca.activity_month, 6, 2) AS INTEGER)
        - CAST(SUBSTR(ca.cohort_month, 6, 2) AS INTEGER)
    ) AS month_number,
    ca.active_customers,
    cs.cohort_customers,
    ROUND(
        100.0 * ca.active_customers
        / NULLIF(cs.cohort_customers, 0),
        2
    ) AS retention_rate
FROM cohort_activity ca
JOIN cohort_sizes cs
    ON ca.cohort_month = cs.cohort_month
ORDER BY ca.cohort_month, month_number
""".strip()
    # RFM segment customers
    rfm_segment = None

    if "lost" in q:
        rfm_segment = "lost"
    elif "potential loyalist" in q:
        rfm_segment = "potential"
    elif "champion" in q:
        rfm_segment = "champions"
    elif "loyal" in q:
        rfm_segment = "loyal"
    elif "need attention" in q or "needs attention" in q:
        rfm_segment = "attention"

    if rfm_segment:
        conditions = {
            "lost": "r_score <= 2 AND f_score <= 2",
            "potential": "r_score >= 4",
            "champions": "r_score >= 4 AND f_score >= 4 AND m_score >= 4",
            "loyal": "r_score >= 4 AND f_score >= 3 AND NOT (f_score >= 4 AND m_score >= 4)",
            "attention": """
                NOT (
                    (r_score >= 4 AND f_score >= 4 AND m_score >= 4)
                    OR (r_score >= 4 AND f_score >= 3)
                    OR (r_score >= 4)
                    OR (r_score <= 2 AND f_score >= 3)
                    OR (r_score <= 2 AND f_score <= 2)
                )
            """
        }

        labels = {
            "lost": "Lost Customers",
            "potential": "Potential Loyalists",
            "champions": "Champions",
            "loyal": "Loyal Customers",
            "attention": "Needs Attention"
        }

        return f"""
WITH rfm AS (
    SELECT
        c.customer_id,
        c.customer_name,
        CAST(
            julianday((SELECT MAX(order_date) FROM orders)) - julianday(MAX(o.order_date))
            AS INTEGER
        ) AS recency,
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
),
scored AS (
    SELECT
        *,
        NTILE(5) OVER (ORDER BY recency DESC, customer_id) AS r_score,
        NTILE(5) OVER (ORDER BY frequency, customer_id) AS f_score,
        NTILE(5) OVER (ORDER BY monetary, customer_id) AS m_score
    FROM rfm
)
SELECT
    customer_id,
    customer_name,
    recency,
    frequency,
    ROUND(monetary, 2) AS monetary,
    r_score,
    f_score,
    m_score,
    r_score + f_score + m_score AS rfm_score,
    '{labels[rfm_segment]}' AS segment
FROM scored
WHERE {conditions[rfm_segment]}
ORDER BY rfm_score DESC, monetary DESC
""".strip()
    # RFM At Risk customers
    if "at risk" in q:
        return """
WITH rfm AS (
    SELECT
        c.customer_id,
        c.customer_name,
        CAST(
            julianday((SELECT MAX(order_date) FROM orders)) - julianday(MAX(o.order_date))
            AS INTEGER
        ) AS recency,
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
),
scored AS (
    SELECT
        *,
        NTILE(5) OVER (ORDER BY recency DESC, customer_id) AS r_score,
        NTILE(5) OVER (ORDER BY frequency, customer_id) AS f_score,
        NTILE(5) OVER (ORDER BY monetary, customer_id) AS m_score
    FROM rfm
)
SELECT
    customer_id,
    customer_name,
    recency,
    frequency,
    ROUND(monetary, 2) AS monetary,
    r_score,
    f_score,
    m_score,
    r_score + f_score + m_score AS rfm_score,
    'At Risk' AS segment
FROM scored
WHERE r_score <= 2
  AND f_score >= 3
ORDER BY rfm_score DESC, monetary DESC
""".strip()
    # Top-N customers by RFM score
    if (
        "rfm" in q
        and "customer" in q
        and direction == "DESC"
    ):
        limit = ranking_limit(q)

        return f"""
WITH rfm AS (
    SELECT
        c.customer_id,
        c.customer_name,
        CAST(
            julianday((SELECT MAX(order_date) FROM orders)) - julianday(MAX(o.order_date))
            AS INTEGER
        ) AS recency,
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
),
scored AS (
    SELECT
        *,
        NTILE(5) OVER (ORDER BY recency DESC, customer_id) AS r_score,
        NTILE(5) OVER (ORDER BY frequency, customer_id) AS f_score,
        NTILE(5) OVER (ORDER BY monetary, customer_id) AS m_score
    FROM rfm
)
SELECT
    customer_id,
    customer_name,
    recency,
    frequency,
    ROUND(monetary, 2) AS monetary,
    r_score,
    f_score,
    m_score,
    r_score + f_score + m_score AS rfm_score,
    CASE
        WHEN r_score >= 4 AND f_score >= 4 AND m_score >= 4
            THEN 'Champions'
        WHEN r_score >= 4 AND f_score >= 3
            THEN 'Loyal Customers'
        WHEN r_score >= 4
            THEN 'Potential Loyalists'
        WHEN r_score <= 2 AND f_score >= 3
            THEN 'At Risk'
        WHEN r_score <= 2 AND f_score <= 2
            THEN 'Lost Customers'
        ELSE 'Needs Attention'
    END AS segment
FROM scored
ORDER BY rfm_score DESC, monetary DESC
{limit}
""".strip()
    # RFM customer analysis
    if "rfm" in q or (
        "recency" in q
        and "frequency" in q
        and "monetary" in q
    ):
        customer_match = re.search(
            r"customer[_\s]?(\d+)",
            q
        )

        customer_filter = ""
        if customer_match:
            customer_filter = (
                f"WHERE customer_id = {int(customer_match.group(1))}"
            )

        return f"""       

WITH rfm AS (
    SELECT
        c.customer_id,
        c.customer_name,
        CAST(
            julianday((SELECT MAX(order_date) FROM orders)) - julianday(MAX(o.order_date))
            AS INTEGER
        ) AS recency,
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
),
scored AS (
    SELECT
        *,
        NTILE(5) OVER (ORDER BY recency DESC, customer_id) AS r_score,
        NTILE(5) OVER (ORDER BY frequency, customer_id) AS f_score,
        NTILE(5) OVER (ORDER BY monetary, customer_id) AS m_score
    FROM rfm
)
SELECT
    customer_id,
    customer_name,
    recency,
    frequency,
    ROUND(monetary, 2) AS monetary,
    r_score,
    f_score,
    m_score,
    r_score + f_score + m_score AS rfm_score,
    CASE
        WHEN r_score >= 4 AND f_score >= 4 AND m_score >= 4
            THEN 'Champions'
        WHEN r_score >= 4 AND f_score >= 3
            THEN 'Loyal Customers'
        WHEN r_score >= 4
            THEN 'Potential Loyalists'
        WHEN r_score <= 2 AND f_score >= 3
            THEN 'At Risk'
        WHEN r_score <= 2 AND f_score <= 2
            THEN 'Lost Customers'
        ELSE 'Needs Attention'
    END AS segment
FROM scored
{customer_filter}
ORDER BY rfm_score DESC, monetary DESC
""".strip()
    if is_performance(q):
        where = f"WHERE {filt}" if filt else ""
        return f"""
SELECT
    {revenue_expr()} AS completed_revenue,
    COUNT(o.order_id) AS total_orders,
    ROUND(100.0 * COUNT(CASE WHEN o.status = 'Cancelled' THEN 1 END) / COUNT(o.order_id), 2) AS cancellation_rate,
    ROUND(100.0 * COUNT(CASE WHEN o.status = 'Refunded' THEN 1 END) / COUNT(o.order_id), 2) AS refund_rate,
    ROUND(
        1.0 * {revenue_expr()} / COUNT(CASE WHEN o.status = 'Completed' THEN 1 END),
        2
    ) AS average_order_value
FROM orders o
{where}
""".strip()
    # Revenue comparison between 2024 and 2025
    if (
        has_revenue(q)
        and any(
            phrase in q
            for phrase in [
                "compared to",
                "compare",
                "comparison",
                "increase from",
                "decrease from",
                "change from",
                "vs",
                "versus"
            ]
        )
        and "2024" in q
        and "2025" in q
        and not has_dimension(q, "city")
        and not has_dimension(q, "category")
        and not any(
            phrase in q
            for phrase in [
                "each month",
                "every month",
                "monthly",
                "month by month",
                "month-wise",
                "by month"
            ]
        )
    ):

        return """
WITH yearly_revenue AS (
    SELECT
        SUBSTR(o.order_date, 1, 4) AS year,
        SUM(
            CASE
                WHEN o.status = 'Completed'
                THEN o.revenue
                ELSE 0
            END
        ) AS completed_revenue
    FROM orders o
    WHERE o.order_date >= '2024-01-01'
      AND o.order_date < '2026-01-01'
    GROUP BY SUBSTR(o.order_date, 1, 4)
)
SELECT
    y24.completed_revenue AS revenue_2024,
    y25.completed_revenue AS revenue_2025,
    y25.completed_revenue - y24.completed_revenue AS revenue_change,
    ROUND(
        100.0 * (y25.completed_revenue - y24.completed_revenue)
        / NULLIF(y24.completed_revenue, 0),
        2
    ) AS revenue_change_percent
FROM yearly_revenue y24
JOIN yearly_revenue y25
    ON y24.year = '2024'
   AND y25.year = '2025'
""".strip()
    # AOV comparison between 2024 and 2025
    if is_aov(q) and any(
        phrase in q
        for phrase in [
            "compared to",
            "compare",
            "comparison",
            "increase from",
            "decrease from",
            "change from",
            "vs",
            "versus"
        ]
    ) and "2024" in q and "2025" in q \
    and not has_dimension(q, "city") \
    and not has_dimension(q, "category"):

        return """
WITH yearly_aov AS (
    SELECT
        SUBSTR(o.order_date, 1, 4) AS year,
        1.0 * SUM(
            CASE
                WHEN o.status = 'Completed'
                THEN o.revenue
                ELSE 0
            END
        ) / NULLIF(
            COUNT(
                CASE
                    WHEN o.status = 'Completed'
                    THEN 1
                END
            ),
            0
        ) AS average_order_value
    FROM orders o
    WHERE o.order_date >= '2024-01-01'
      AND o.order_date < '2026-01-01'
    GROUP BY SUBSTR(o.order_date, 1, 4)
)
SELECT
    ROUND(y24.average_order_value, 2) AS aov_2024,
    ROUND(y25.average_order_value, 2) AS aov_2025,
    ROUND(
        y25.average_order_value - y24.average_order_value,
        2
    ) AS aov_change,
    ROUND(
        100.0 * (
            y25.average_order_value - y24.average_order_value
        ) / NULLIF(y24.average_order_value, 0),
        2
    ) AS aov_change_percent
FROM yearly_aov y24
JOIN yearly_aov y25
    ON y24.year = '2024'
   AND y25.year = '2025'
""".strip()
    # Cancellation Rate comparison between 2024 and 2025
    if (
        (
            "cancellation rate" in q
            or "cancellation percentage" in q
            or "cancel rate" in q
        )
        and (
            "cancellation rate" in q
            or "cancellation percentage" in q
            or "cancel rate" in q
        )
        and any(
            phrase in q
            for phrase in [
                "compared to",
                "compare",
                "change",
                "difference"
            ]
        )
        and "2024" in q
        and "2025" in q
    ):

        return """
WITH yearly_cancellation AS (
    SELECT
        SUBSTR(o.order_date, 1, 4) AS year,
        100.0 * COUNT(
            CASE
                WHEN o.status = 'Cancelled'
                THEN 1
            END
        ) / NULLIF(COUNT(o.order_id), 0) AS cancellation_rate
    FROM orders o
    WHERE o.order_date >= '2024-01-01'
      AND o.order_date < '2026-01-01'
    GROUP BY SUBSTR(o.order_date, 1, 4)
)
SELECT
    ROUND(y24.cancellation_rate, 2) AS cancellation_rate_2024,
    ROUND(y25.cancellation_rate, 2) AS cancellation_rate_2025,
    ROUND(
        y25.cancellation_rate - y24.cancellation_rate,
        2
    ) AS cancellation_rate_change,
    ROUND(
        100.0 * (
            y25.cancellation_rate - y24.cancellation_rate
        ) / NULLIF(y24.cancellation_rate, 0),
        2
    ) AS cancellation_rate_change_percent
FROM yearly_cancellation y24
JOIN yearly_cancellation y25
    ON y24.year = '2024'
   AND y25.year = '2025'
""".strip()
    # Refund Rate comparison between 2024 and 2025
    if (
        (
            "refund rate" in q
            or "refund percentage" in q
            or "refund percent" in q
        )
        and any(
            phrase in q
            for phrase in [
                "compared to",
                "compare",
                "comparison",
                "increase from",
                "decrease from",
                "change from",
                "vs",
                "versus"
            ]
        )
        and "2024" in q
        and "2025" in q
    ):

        return """
WITH yearly_refund AS (
    SELECT
        SUBSTR(o.order_date, 1, 4) AS year,
        100.0 * COUNT(
            CASE
                WHEN o.status = 'Refunded'
                THEN 1
            END
        ) / NULLIF(COUNT(o.order_id), 0) AS refund_rate
    FROM orders o
    WHERE o.order_date >= '2024-01-01'
      AND o.order_date < '2026-01-01'
    GROUP BY SUBSTR(o.order_date, 1, 4)
)
SELECT
    ROUND(y24.refund_rate, 2) AS refund_rate_2024,
    ROUND(y25.refund_rate, 2) AS refund_rate_2025,
    ROUND(
        y25.refund_rate - y24.refund_rate,
        2
    ) AS refund_rate_change,
    ROUND(
        100.0 * (
            y25.refund_rate - y24.refund_rate
        ) / NULLIF(y24.refund_rate, 0),
        2
    ) AS refund_rate_change_percent
FROM yearly_refund y24
JOIN yearly_refund y25
    ON y24.year = '2024'
   AND y25.year = '2025'
""".strip()
    # Monthly revenue comparison between 2024 and 2025
    if (
        has_revenue(q)
        and any(
            phrase in q
            for phrase in [
                "each month",
                "every month",
                "monthly",
                "month by month",
                "month-wise",
                "by month"
            ]
        )
        and any(
            phrase in q
            for phrase in [
                "compared to",
                "compare",
                "comparison",
                "vs",
                "versus",
                "change"
            ]
        )
        and "2024" in q
        and "2025" in q
    ):

        return """
WITH monthly_revenue AS (
    SELECT
        SUBSTR(o.order_date, 6, 2) AS month,
        SUBSTR(o.order_date, 1, 4) AS year,
        SUM(
            CASE
                WHEN o.status = 'Completed'
                THEN o.revenue
                ELSE 0
            END
        ) AS completed_revenue
    FROM orders o
    WHERE o.order_date >= '2024-01-01'
      AND o.order_date < '2026-01-01'
    GROUP BY
        SUBSTR(o.order_date, 1, 4),
        SUBSTR(o.order_date, 6, 2)
)
SELECT
    m24.month AS month,
    m24.completed_revenue AS revenue_2024,
    m25.completed_revenue AS revenue_2025,
    m25.completed_revenue - m24.completed_revenue AS revenue_change,
    ROUND(
        100.0 * (
            m25.completed_revenue - m24.completed_revenue
        ) / NULLIF(m24.completed_revenue, 0),
        2
    ) AS revenue_change_percent
FROM monthly_revenue m24
JOIN monthly_revenue m25
    ON m24.month = m25.month
   AND m24.year = '2024'
   AND m25.year = '2025'
ORDER BY m24.month
""".strip()
    # City revenue comparison between 2024 and 2025
    if (
        has_revenue(q)
        and any(
            phrase in q
            for phrase in [
                "compared to",
                "compare",
                "comparison",
                "change",
                "vs",
                "versus"
            ]
        )
                and any(
            phrase in q
            for phrase in [
                "by city",
"city by city",
"each city",
"every city",
"city aov",
"aov by city"
            ]
        )
        and "2024" in q
        and "2025" in q
    ):

        return """
WITH city_revenue AS (
    SELECT
        c.city,
        SUBSTR(o.order_date, 1, 4) AS year,
        SUM(
            CASE
                WHEN o.status = 'Completed'
                THEN o.revenue
                ELSE 0
            END
        ) AS completed_revenue
    FROM orders o
    JOIN customers c
        ON o.customer_id = c.customer_id
    WHERE o.order_date >= '2024-01-01'
      AND o.order_date < '2026-01-01'
    GROUP BY
        c.city,
        SUBSTR(o.order_date, 1, 4)
)
SELECT
    r24.city,
    r24.completed_revenue AS revenue_2024,
    r25.completed_revenue AS revenue_2025,
    r25.completed_revenue - r24.completed_revenue AS revenue_change,
    ROUND(
        100.0 * (
            r25.completed_revenue - r24.completed_revenue
        ) / NULLIF(r24.completed_revenue, 0),
        2
    ) AS revenue_change_percent
FROM city_revenue r24
JOIN city_revenue r25
    ON r24.city = r25.city
   AND r24.year = '2024'
   AND r25.year = '2025'
ORDER BY r24.city
""".strip()
    # Category revenue comparison between 2024 and 2025
    if (
        has_revenue(q)
        and any(
            phrase in q
            for phrase in [
                "compared to",
                "compare",
                "comparison",
                "change",
                "vs",
                "versus"
            ]
        )
        and any(
    phrase in q
    for phrase in [
        "by category",
        "category by category",
        "each category",
        "every category",
        "category revenue",
        "revenue by category"
    ]
)
        and "2024" in q
        and "2025" in q
    ):

        return """
WITH category_revenue AS (
    SELECT
        p.category,
        SUBSTR(o.order_date, 1, 4) AS year,
        SUM(
            CASE
                WHEN o.status = 'Completed'
                THEN o.revenue
                ELSE 0
            END
        ) AS completed_revenue
    FROM orders o
    JOIN products p
        ON o.product_id = p.product_id
    WHERE o.order_date >= '2024-01-01'
      AND o.order_date < '2026-01-01'
    GROUP BY
        p.category,
        SUBSTR(o.order_date, 1, 4)
)
SELECT
    r24.category,
    r24.completed_revenue AS revenue_2024,
    r25.completed_revenue AS revenue_2025,
    r25.completed_revenue - r24.completed_revenue AS revenue_change,
    ROUND(
        100.0 * (
            r25.completed_revenue - r24.completed_revenue
        ) / NULLIF(r24.completed_revenue, 0),
        2
    ) AS revenue_change_percent
FROM category_revenue r24
JOIN category_revenue r25
    ON r24.category = r25.category
   AND r24.year = '2024'
   AND r25.year = '2025'
ORDER BY r24.category
""".strip()
    # Revenue ranking by customer segment
    if has_revenue(q) and direction and (
    "segment" in q
    or "segments" in q
):
        where = f"WHERE {filt}" if filt else ""

        return f"""
SELECT
    c.segment,
    {revenue_expr()} AS completed_revenue
FROM orders o
JOIN customers c
    ON o.customer_id = c.customer_id
{where}
GROUP BY c.segment
ORDER BY completed_revenue {direction}
{rank_limit}
""".strip()

    # Order ranking by customer
    if (
        direction
        and any(word in q for word in ["order", "orders"])
        and ("customer" in q or "customers" in q)
    ):
        where = f"WHERE {filt}" if filt else ""

        return f"""
SELECT
    c.customer_id,
    c.customer_name,
    COUNT(o.order_id) AS total_orders
FROM orders o
JOIN customers c
    ON o.customer_id = c.customer_id
{where}
GROUP BY c.customer_id, c.customer_name
ORDER BY total_orders {direction}
{rank_limit}
""".strip()
    # Revenue ranking by month MUST be checked before generic revenue logic.
    if has_revenue(q) and has_dimension(q, "month") and direction:
        where = f"WHERE {filt}" if filt else ""
        return f"""
SELECT
    SUBSTR(o.order_date, 1, 7) AS month,
    {revenue_expr()} AS completed_revenue
FROM orders o
{where}
GROUP BY SUBSTR(o.order_date, 1, 7)
ORDER BY completed_revenue {direction}
{rank_limit}
""".strip()

    if has_revenue(q) and has_dimension(q, "city") and direction:
        where = f"WHERE {filt}" if filt else ""
        return f"""
SELECT
    c.city,
    {revenue_expr()} AS completed_revenue
FROM orders o
JOIN customers c ON o.customer_id = c.customer_id
{where}
GROUP BY c.city
ORDER BY completed_revenue {direction}
LIMIT 1
""".strip()

    if has_revenue(q) and has_dimension(q, "category") and direction:
        where = f"WHERE {filt}" if filt else ""
        return f"""
SELECT
    p.category,
    {revenue_expr()} AS completed_revenue
FROM orders o
JOIN products p ON o.product_id = p.product_id
{where}
GROUP BY p.category
ORDER BY completed_revenue {direction}
LIMIT 1
""".strip()

    # Monthly completed revenue grouped by city
    if (
        has_revenue(q)
        and has_dimension(q, "month")
        and has_dimension(q, "city")
    ):
        where = f"WHERE {filt}" if filt else ""

        return f"""
SELECT
    SUBSTR(o.order_date, 1, 7) AS month,
    c.city,
    {revenue_expr()} AS completed_revenue
FROM orders o
JOIN customers c
    ON o.customer_id = c.customer_id
{where}
GROUP BY
    SUBSTR(o.order_date, 1, 7),
    c.city
ORDER BY
    month,
    c.city
""".strip()
    
    if has_revenue(q) and has_dimension(q, "month"):
        if year:
            return f"""
SELECT
    SUBSTR(o.order_date, 1, 7) AS month,
    {revenue_expr()} AS completed_revenue
FROM orders o
WHERE o.order_date >= '{year}-01-01'
  AND o.order_date < '{year + 1}-01-01'
GROUP BY SUBSTR(o.order_date, 1, 7)
ORDER BY SUBSTR(o.order_date, 1, 7)
""".strip()
        return f"""
SELECT
    SUBSTR(o.order_date, 1, 7) AS month,
    {revenue_expr()} AS completed_revenue
FROM orders o
GROUP BY SUBSTR(o.order_date, 1, 7)
ORDER BY SUBSTR(o.order_date, 1, 7)
""".strip()

    if has_revenue(q) and ("by city" in q or "for each city" in q):
        where = f"WHERE {filt}" if filt else ""
        return f"""
SELECT
    c.city,
    {revenue_expr()} AS completed_revenue
FROM orders o
JOIN customers c ON o.customer_id = c.customer_id
{where}
GROUP BY c.city
ORDER BY c.city
""".strip()

    if has_revenue(q) and ("by category" in q or "for each category" in q):
        where = f"WHERE {filt}" if filt else ""
        return f"""
SELECT
    p.category,
    {revenue_expr()} AS completed_revenue
FROM orders o
JOIN products p ON o.product_id = p.product_id
{where}
GROUP BY p.category
ORDER BY p.category
""".strip()
    # City AOV comparison between 2024 and 2025
    if (
        is_aov(q)
        and any(
            phrase in q
            for phrase in [
                "compared to",
                "compare",
                "comparison",
                "change",
                "vs",
                "versus"
            ]
        )
        and any(
            phrase in q
            for phrase in [
                "by city",
                "city by city",
                "each city",
                "every city",
                "city aov",
                "aov by city"
            ]
        )
        and "2024" in q
        and "2025" in q
    ):
        return """
WITH city_aov AS (
    SELECT
        c.city,
        SUBSTR(o.order_date, 1, 4) AS year,
        1.0 * SUM(
            CASE
                WHEN o.status = 'Completed'
                THEN o.revenue
                ELSE 0
            END
        ) / NULLIF(
            COUNT(
                CASE
                    WHEN o.status = 'Completed'
                    THEN 1
                END
            ),
            0
        ) AS average_order_value
    FROM orders o
    JOIN customers c
        ON o.customer_id = c.customer_id
    WHERE o.order_date >= '2024-01-01'
      AND o.order_date < '2026-01-01'
    GROUP BY
        c.city,
        SUBSTR(o.order_date, 1, 4)
)
SELECT
    a24.city,
    ROUND(a24.average_order_value, 2) AS aov_2024,
    ROUND(a25.average_order_value, 2) AS aov_2025,
    ROUND(
        a25.average_order_value - a24.average_order_value,
        2
    ) AS aov_change,
    ROUND(
        100.0 * (
            a25.average_order_value - a24.average_order_value
        ) / NULLIF(a24.average_order_value, 0),
        2
    ) AS aov_change_percent
FROM city_aov a24
JOIN city_aov a25
    ON a24.city = a25.city
   AND a24.year = '2024'
   AND a25.year = '2025'
ORDER BY a24.city
""".strip()
    # Category AOV comparison between 2024 and 2025
    if (
        is_aov(q)
        and any(
            phrase in q
            for phrase in [
                "compared to",
                "compare",
                "comparison",
                "change",
                "vs",
                "versus"
            ]
        )
        and any(
            phrase in q
            for phrase in [
                "by category",
                "category by category",
                "each category",
                "every category",
                "category aov",
                "aov by category"
            ]
        )
        and "2024" in q
        and "2025" in q
    ):
        return """
WITH category_aov AS (
    SELECT
        p.category,
        SUBSTR(o.order_date, 1, 4) AS year,
        1.0 * SUM(
            CASE
                WHEN o.status = 'Completed'
                THEN o.revenue
                ELSE 0
            END
        ) / NULLIF(
            COUNT(
                CASE
                    WHEN o.status = 'Completed'
                    THEN 1
                END
            ),
            0
        ) AS average_order_value
    FROM orders o
    JOIN products p
        ON o.product_id = p.product_id
    WHERE o.order_date >= '2024-01-01'
      AND o.order_date < '2026-01-01'
    GROUP BY
        p.category,
        SUBSTR(o.order_date, 1, 4)
)
SELECT
    a24.category,
    ROUND(a24.average_order_value, 2) AS aov_2024,
    ROUND(a25.average_order_value, 2) AS aov_2025,
    ROUND(
        a25.average_order_value - a24.average_order_value,
        2
    ) AS aov_change,
    ROUND(
        100.0 * (
            a25.average_order_value - a24.average_order_value
        ) / NULLIF(a24.average_order_value, 0),
        2
    ) AS aov_change_percent
FROM category_aov a24
JOIN category_aov a25
    ON a24.category = a25.category
   AND a24.year = '2024'
   AND a25.year = '2025'
ORDER BY a24.category
""".strip()
    # AOV for a specific customer segment
    if is_aov(q) and segment:
        where_parts = []

        if filt:
            where_parts.append(filt)

        where_parts.append("LOWER(c.segment) = ?")
        params.append(segment)

        where = "WHERE " + " AND ".join(where_parts)

        return f"""
SELECT
    ROUND(
        1.0 * {revenue_expr()}
        / NULLIF(
            COUNT(
                CASE WHEN o.status = 'Completed' THEN 1 END
            ),
            0
        ),
        2
    ) AS average_order_value
FROM orders o
JOIN customers c
    ON o.customer_id = c.customer_id
{where}
""".strip()
    # Cancellation rate for a specific customer segment
    if (
        ("cancellation rate" in q
         or "cancellation percentage" in q
         or "cancel rate" in q)
        and segment
    ):
        where_parts = []

        if filt:
            where_parts.append(filt)

        where_parts.append("LOWER(c.segment) = ?")
        params.append(segment)

        where = "WHERE " + " AND ".join(where_parts)

        return f"""
SELECT
    ROUND(
        100.0 * COUNT(
            CASE WHEN o.status = 'Cancelled' THEN 1 END
        ) / NULLIF(COUNT(o.order_id), 0),
        2
    ) AS cancellation_rate
FROM orders o
JOIN customers c
    ON o.customer_id = c.customer_id
{where}
""".strip()
    # Refund rate for a specific customer segment
    if (
        ("refund rate" in q
         or "refund percentage" in q
         or "refund percent" in q)
        and segment
    ):
        where_parts = []

        if filt:
            where_parts.append(filt)

        where_parts.append("LOWER(c.segment) = ?")
        params.append(segment)

        where = "WHERE " + " AND ".join(where_parts)

        return f"""
SELECT
    ROUND(
        100.0 * COUNT(
            CASE WHEN o.status = 'Refunded' THEN 1 END
        ) / NULLIF(COUNT(o.order_id), 0),
        2
    ) AS refund_rate
FROM orders o
JOIN customers c
    ON o.customer_id = c.customer_id
{where}
""".strip()
    # Monthly revenue trend
    if has_revenue(q) and has_dimension(q, "month"):
        where = f"WHERE {filt}" if filt else ""

        return f"""
SELECT
    SUBSTR(o.order_date, 1, 7) AS month,
    {revenue_expr()} AS completed_revenue
FROM orders o
{where}
GROUP BY SUBSTR(o.order_date, 1, 7)
ORDER BY month
""".strip()
    # Monthly order trend
    if (
    is_orders(q)
    and has_dimension(q, "month")
    and not is_aov(q)
):
        where = f"WHERE {filt}" if filt else ""
        print("DEBUG direction:", direction)
        order_clause = (
            f"ORDER BY total_orders {direction} {rank_limit}"
            if direction
            else "ORDER BY month"
        )

        return f"""
SELECT
    SUBSTR(o.order_date, 1, 7) AS month,
    COUNT(o.order_id) AS total_orders
FROM orders o
{where}
GROUP BY SUBSTR(o.order_date, 1, 7)
{order_clause}
""".strip()
    # Monthly cancellation rate trend
    if (
        ("cancellation rate" in q
         or "cancellation percentage" in q
         or "cancel rate" in q)
        and has_dimension(q, "month")
    ):
        where = f"WHERE {filt}" if filt else ""

        return f"""
SELECT
    SUBSTR(o.order_date, 1, 7) AS month,
    ROUND(
        100.0 * COUNT(
            CASE WHEN o.status = 'Cancelled' THEN 1 END
        ) / NULLIF(COUNT(o.order_id), 0),
        2
    ) AS cancellation_rate
FROM orders o
{where}
GROUP BY SUBSTR(o.order_date, 1, 7)
ORDER BY month
""".strip()
    # Monthly refund rate trend
    if (
        ("refund rate" in q
         or "refund percentage" in q
         or "refund percent" in q)
        and has_dimension(q, "month")
    ):
        where = f"WHERE {filt}" if filt else ""

        return f"""
SELECT
    SUBSTR(o.order_date, 1, 7) AS month,
    ROUND(
        100.0 * COUNT(
            CASE WHEN o.status = 'Refunded' THEN 1 END
        ) / NULLIF(COUNT(o.order_id), 0),
        2
    ) AS refund_rate
FROM orders o
{where}
GROUP BY SUBSTR(o.order_date, 1, 7)
ORDER BY month
""".strip()
    if is_aov(q):
        # Monthly AOV
        if has_dimension(q, "month"):
            where = f"WHERE {filt}" if filt else ""
            order_clause = (
                f"ORDER BY average_order_value {direction} {rank_limit}"
                if direction
                else "ORDER BY month"
            )

            return f"""
SELECT
    SUBSTR(o.order_date, 1, 7) AS month,
    ROUND(
        1.0 * {revenue_expr()}
        / COUNT(CASE WHEN o.status = 'Completed' THEN 1 END),
        2
    ) AS average_order_value
FROM orders o
{where}
GROUP BY SUBSTR(o.order_date, 1, 7)
{order_clause}
""".strip()       

        # AOV ranking by city
        if has_dimension(q, "city") and direction:
            where = f"WHERE {filt}" if filt else ""

            return f"""
SELECT
    c.city,
    ROUND(
        1.0 * {revenue_expr()}
        / COUNT(CASE WHEN o.status = 'Completed' THEN 1 END),
        2
    ) AS average_order_value
FROM orders o
JOIN customers c
    ON o.customer_id = c.customer_id
{where}
GROUP BY c.city
ORDER BY average_order_value {direction}
{rank_limit}
""".strip()

        # AOV ranking by category
        if has_dimension(q, "category") and direction:
            where = f"WHERE {filt}" if filt else ""

            return f"""
SELECT
    p.category,
    ROUND(
        1.0 * {revenue_expr()}
        / COUNT(CASE WHEN o.status = 'Completed' THEN 1 END),
        2
    ) AS average_order_value
FROM orders o
JOIN products p
    ON o.product_id = p.product_id
{where}
GROUP BY p.category
ORDER BY average_order_value {direction}
LIMIT 1
""".strip()

        # AOV by city
        if has_dimension(q, "city"):
            where = f"WHERE {filt}" if filt else ""

            return f"""
SELECT
    c.city,
    ROUND(
        1.0 * {revenue_expr()}
        / COUNT(CASE WHEN o.status = 'Completed' THEN 1 END),
        2
    ) AS average_order_value
FROM orders o
JOIN customers c
    ON o.customer_id = c.customer_id
{where}
GROUP BY c.city
ORDER BY c.city
""".strip()

        # AOV by category
        if has_dimension(q, "category") and not any(
    category in q
    for category in dimension_values("category")
):
            where = f"WHERE {filt}" if filt else ""

            return f"""
SELECT
    p.category,
    ROUND(
        1.0 * {revenue_expr()}
        / COUNT(CASE WHEN o.status = 'Completed' THEN 1 END),
        2
    ) AS average_order_value
FROM orders o
JOIN products p
    ON o.product_id = p.product_id
{where}
GROUP BY p.category
ORDER BY p.category
""".strip()


        # AOV for a specific city and category
        cities = dimension_values("city")

        categories = dimension_values("category")

        city = next((name for name in cities if name in q), None)
        category = next((name for name in categories if name in q), None)

        if city and category:
            where_parts = []

            if filt:
                where_parts.append(filt)

            where_parts.append("LOWER(c.city) = ?")
            params.append(city)

            where_parts.append("LOWER(p.category) = ?")
            params.append(category)

            where = "WHERE " + " AND ".join(where_parts)

            return f"""
SELECT
    ROUND(
        1.0 * {revenue_expr()}
        / COUNT(CASE WHEN o.status = 'Completed' THEN 1 END),
        2
    ) AS average_order_value
FROM orders o
JOIN customers c
    ON o.customer_id = c.customer_id
JOIN products p
    ON o.product_id = p.product_id
{where}
""".strip()

        # AOV for a specific city
        cities = dimension_values("city")

        city = next(
            (name for name in cities if name in q),
            None
        )

        if city:
            where_parts = []

            if filt:
                where_parts.append(filt)

            where_parts.append("LOWER(c.city) = ?")
            params.append(city)

            where = "WHERE " + " AND ".join(where_parts)

            return f"""
SELECT
    ROUND(
        1.0 * {revenue_expr()}
        / COUNT(CASE WHEN o.status = 'Completed' THEN 1 END),
        2
    ) AS average_order_value
FROM orders o
JOIN customers c
    ON o.customer_id = c.customer_id
{where}
""".strip()

        # AOV for a specific category
        categories = dimension_values("category")

        category = next(
            (name for name in categories if name in q),
            None
        )

        if category:
            where_parts = []

            if filt:
                where_parts.append(filt)

            where_parts.append("LOWER(p.category) = ?")
            params.append(category)

            where = "WHERE " + " AND ".join(where_parts)

            return f"""
SELECT
    ROUND(
        1.0 * {revenue_expr()}
        / COUNT(CASE WHEN o.status = 'Completed' THEN 1 END),
        2
    ) AS average_order_value
FROM orders o
JOIN products p
    ON o.product_id = p.product_id
{where}
""".strip()

        # General AOV
        where = f"WHERE {filt}" if filt else ""

        return f"""
SELECT
    ROUND(
        1.0 * {revenue_expr()}
        / COUNT(CASE WHEN o.status = 'Completed' THEN 1 END),
        2
    ) AS average_order_value
FROM orders o
{where}
""".strip()

    if (
    "cancellation rate" in q
    or "cancellation percentage" in q
    or "cancelled percentage" in q
    or "percentage" in q and "cancelled" in q
):
        # Cancellation rate for a specific city and category
        cities = dimension_values("city")

        categories = dimension_values("category")

        city = next((name for name in cities if name in q), None)
        category = next((name for name in categories if name in q), None)

        if city and category:
            where_parts = []

            if filt:
                where_parts.append(filt)

            where_parts.append("LOWER(c.city) = ?")
            params.append(city)

            where_parts.append("LOWER(p.category) = ?")
            params.append(category)

            where = "WHERE " + " AND ".join(where_parts)

            return f"""
SELECT
    ROUND(
        100.0 * COUNT(
            CASE WHEN o.status = 'Cancelled' THEN 1 END
        ) / COUNT(o.order_id),
        2
    ) AS cancellation_rate
FROM orders o
JOIN customers c
    ON o.customer_id = c.customer_id
JOIN products p
    ON o.product_id = p.product_id
{where}
""".strip()
        # Cancellation rate for a specific city
        cities = dimension_values("city")

        city = next(
            (name for name in cities if name in q),
            None
        )

        if city:
            where_parts = []

            if filt:
                where_parts.append(filt)

            where_parts.append("LOWER(c.city) = ?")
            params.append(city)

            where = "WHERE " + " AND ".join(where_parts)

            return f"""
SELECT
    ROUND(
        100.0 * COUNT(
            CASE WHEN o.status = 'Cancelled' THEN 1 END
        ) / COUNT(o.order_id),
        2
    ) AS cancellation_rate
FROM orders o
JOIN customers c
    ON o.customer_id = c.customer_id
{where}
""".strip()
        # Highest/lowest cancellation rate by month
        if has_dimension(q, "month"):
            where = f"WHERE {filt}" if filt else ""

            if direction:
                order = f"ORDER BY cancellation_rate {direction}"
                limit = "LIMIT 1"
            else:
                order = "ORDER BY SUBSTR(o.order_date, 1, 7)"
                limit = ""

            return f"""
SELECT
    SUBSTR(o.order_date, 1, 7) AS month,
    ROUND(
        100.0 * COUNT(
            CASE WHEN o.status = 'Cancelled' THEN 1 END
        ) / COUNT(o.order_id),
        2
    ) AS cancellation_rate
FROM orders o
{where}
GROUP BY SUBSTR(o.order_date, 1, 7)
{order}
{limit}
""".strip()

        # Cancellation rate by city
        if has_dimension(q, "city"):
            where = f"WHERE {filt}" if filt else ""
            order = f"ORDER BY cancellation_rate {direction}" if direction else "ORDER BY c.city"
            limit = "LIMIT 1" if direction else ""

            return f"""
SELECT
    c.city,
    ROUND(
        100.0 * COUNT(CASE WHEN o.status = 'Cancelled' THEN 1 END)
        / COUNT(o.order_id),
        2
    ) AS cancellation_rate
FROM orders o
JOIN customers c ON o.customer_id = c.customer_id
{where}
GROUP BY c.city
{order}
{limit}
""".strip()

        # Cancellation rate for a specific category
        categories = dimension_values("category")

        category = next(
            (name for name in categories if name in q),
            None
        )

        if category:
            where_parts = []

            if filt:
                where_parts.append(filt)

            where_parts.append("LOWER(p.category) = ?")
            params.append(category)

            where = "WHERE " + " AND ".join(where_parts)

            return f"""
SELECT
    ROUND(
        100.0 * COUNT(
            CASE WHEN o.status = 'Cancelled' THEN 1 END
        ) / COUNT(o.order_id),
        2
    ) AS cancellation_rate
FROM orders o
JOIN products p
    ON o.product_id = p.product_id
{where}
""".strip()

        # Cancellation rate by category
        if has_dimension(q, "category"):
            where = f"WHERE {filt}" if filt else ""
            order = f"ORDER BY cancellation_rate {direction}" if direction else "ORDER BY p.category"
            limit = "LIMIT 1" if direction else ""

            return f"""
SELECT
    p.category,
    ROUND(
        100.0 * COUNT(CASE WHEN o.status = 'Cancelled' THEN 1 END)
        / COUNT(o.order_id),
        2
    ) AS cancellation_rate
FROM orders o
JOIN products p ON o.product_id = p.product_id
{where}
GROUP BY p.category
{order}
{limit}
""".strip()

        # Overall cancellation rate
        where = f"WHERE {filt}" if filt else ""

        return f"""
SELECT
    ROUND(
        100.0 * COUNT(CASE WHEN o.status = 'Cancelled' THEN 1 END)
        / COUNT(o.order_id),
        2
    ) AS cancellation_rate
FROM orders o
{where}
""".strip()

    # Refund rate
    if (
    "refund rate" in q
    or "refund percentage" in q
    or "refund percent" in q
    or ("percentage" in q and "refunded" in q)
):

        # Refund rate by month
        if has_dimension(q, "month"):
            where = f"WHERE {filt}" if filt else ""

            if direction:
                order = f"ORDER BY refund_rate {direction}"
                limit = "LIMIT 1"
            else:
                order = "ORDER BY month"
                limit = ""

            return f"""
SELECT
    SUBSTR(o.order_date, 1, 7) AS month,
    ROUND(
        100.0 * COUNT(
            CASE WHEN o.status = 'Refunded' THEN 1 END
        ) / COUNT(o.order_id),
        2
    ) AS refund_rate
FROM orders o
{where}
GROUP BY SUBSTR(o.order_date, 1, 7)
{order}
{limit}
""".strip()
        # Refund rate for a specific city and category
        cities = dimension_values("city")

        categories = dimension_values("category")

        city = next((name for name in cities if name in q), None)
        category = next((name for name in categories if name in q), None)

        if city and category:
            where_parts = []

            if filt:
                where_parts.append(filt)

            where_parts.append("LOWER(c.city) = ?")
            params.append(city)

            where_parts.append("LOWER(p.category) = ?")
            params.append(category)

            where = "WHERE " + " AND ".join(where_parts)

            return f"""
SELECT
    ROUND(
        100.0 * COUNT(
            CASE WHEN o.status = 'Refunded' THEN 1 END
        ) / COUNT(o.order_id),
        2
    ) AS refund_rate
FROM orders o
JOIN customers c
    ON o.customer_id = c.customer_id
JOIN products p
    ON o.product_id = p.product_id
{where}
""".strip()
        # Refund rate for a specific city
        cities = dimension_values("city")

        city = next(
            (name for name in cities if name in q),
            None
        )

        if city:
            where_parts = []

            if filt:
                where_parts.append(filt)

            where_parts.append("LOWER(c.city) = ?")
            params.append(city)

            where = "WHERE " + " AND ".join(where_parts)

            return f"""
SELECT
    ROUND(
        100.0 * COUNT(
            CASE WHEN o.status = 'Refunded' THEN 1 END
        ) / COUNT(o.order_id),
        2
    ) AS refund_rate
FROM orders o
JOIN customers c
    ON o.customer_id = c.customer_id
{where}
""".strip()

        if has_dimension(q, "city"):
            where = f"WHERE {filt}" if filt else ""
            order = f"ORDER BY refund_rate {direction}" if direction else "ORDER BY c.city"
            limit = "LIMIT 1" if direction else ""

            return f"""
SELECT
    c.city,
    ROUND(
        100.0 * COUNT(
            CASE WHEN o.status = 'Refunded' THEN 1 END
        ) / COUNT(o.order_id),
        2
    ) AS refund_rate
FROM orders o
JOIN customers c
    ON o.customer_id = c.customer_id
{where}
GROUP BY c.city
{order}
{limit}
""".strip()

        # Refund rate for a specific category
        categories = dimension_values("category")

        category = next(
            (name for name in categories if name in q),
            None
        )

        if category:
            where_parts = []

            if filt:
                where_parts.append(filt)

            where_parts.append("LOWER(p.category) = ?")
            params.append(category)

            where = "WHERE " + " AND ".join(where_parts)

            return f"""
SELECT
    ROUND(
        100.0 * COUNT(
            CASE WHEN o.status = 'Refunded' THEN 1 END
        ) / COUNT(o.order_id),
        2
    ) AS refund_rate
FROM orders o
JOIN products p
    ON o.product_id = p.product_id
{where}
""".strip()
        # Refund rate by category
        if has_dimension(q, "category"):
            where = f"WHERE {filt}" if filt else ""
            order = f"ORDER BY refund_rate {direction}" if direction else "ORDER BY p.category"
            limit = "LIMIT 1" if direction else ""

            return f"""
SELECT
    p.category,
    ROUND(
        100.0 * COUNT(
            CASE WHEN o.status = 'Refunded' THEN 1 END
        ) / COUNT(o.order_id),
        2
    ) AS refund_rate
FROM orders o
JOIN products p ON o.product_id = p.product_id
{where}
GROUP BY p.category
{order}
{limit}
""".strip()

        # Overall refund rate
        where = f"WHERE {filt}" if filt else ""

        return f"""
SELECT
    ROUND(
        100.0 * COUNT(
            CASE WHEN o.status = 'Refunded' THEN 1 END
        ) / COUNT(o.order_id),
        2
    ) AS refund_rate
FROM orders o
{where}
""".strip()

    # Orders table
    if "table" in q and "order" in q:
        where = f"WHERE {filt}" if filt else ""

        return f"""
SELECT
    o.order_id,
    o.customer_id,
    o.product_id,
    o.order_date,
    o.quantity,
    o.status,
    o.revenue
FROM orders o
{where}
ORDER BY o.order_date
LIMIT 100
""".strip()

    # Orders for a specific customer segment
    if is_orders(q) and segment:
        where_parts = []

        if filt:
            where_parts.append(filt)

        where_parts.append("LOWER(c.segment) = ?")
        params.append(segment)

        where = "WHERE " + " AND ".join(where_parts)

        return f"""
SELECT
    COUNT(o.order_id) AS total_orders
FROM orders o
JOIN customers c
    ON o.customer_id = c.customer_id
{where}
""".strip()       

        # Orders ranking/grouping
    if is_orders(q):
        if is_completed_orders(q):
            metric = "COUNT(CASE WHEN o.status = 'Completed' THEN 1 END)"
            alias = "completed_orders"
        elif is_cancelled_orders(q):
            metric = "COUNT(CASE WHEN o.status = 'Cancelled' THEN 1 END)"
            alias = "cancelled_orders"
        elif is_refunded_orders(q):
            metric = "COUNT(CASE WHEN o.status = 'Refunded' THEN 1 END)"
            alias = "refunded_orders"
        else:
            metric = "COUNT(o.order_id)"
            alias = "total_orders"
        # Completed orders for a specific city
        if is_completed_orders(q):
            cities = dimension_values("city")

            city = next(
                (name for name in cities if name in q),
                None
            )

            if city:
                where_parts = []

                if filt:
                    where_parts.append(filt)

                where_parts.append("LOWER(c.city) = ?")
                params.append(city)

                where = "WHERE " + " AND ".join(where_parts)

                return f"""
SELECT
    COUNT(
        CASE WHEN o.status = 'Completed' THEN 1 END
    ) AS completed_orders
FROM orders o
JOIN customers c
    ON o.customer_id = c.customer_id
{where}
""".strip()
        # Completed orders for a specific category
        categories = dimension_values("category")

        category = next(
            (name for name in categories if name in q),
            None
        )

        if is_completed_orders(q) and category:
            where_parts = []

            if filt:
                where_parts.append(filt)

            where_parts.append("LOWER(p.category) = ?")
            params.append(category)

            where = "WHERE " + " AND ".join(where_parts)

            return f"""
SELECT
    COUNT(
        CASE WHEN o.status = 'Completed' THEN 1 END
    ) AS completed_orders
FROM orders o
JOIN products p
    ON o.product_id = p.product_id
{where}
""".strip()
        # Total orders for a specific city
        if not is_completed_orders(q) and not is_cancelled_orders(q) and not is_refunded_orders(q):
            cities = dimension_values("city")

            city = next(
                (name for name in cities if name in q),
                None
            )

            if city:
                where_parts = []

                if filt:
                    where_parts.append(filt)

                where_parts.append("LOWER(c.city) = ?")
                params.append(city)

                where = "WHERE " + " AND ".join(where_parts)

                return f"""
SELECT
    COUNT(o.order_id) AS total_orders
FROM orders o
JOIN customers c
    ON o.customer_id = c.customer_id
{where}
""".strip()           
                # Cancelled orders for a specific city
        if is_cancelled_orders(q):
            cities = dimension_values("city")

            city = next(
                (name for name in cities if name in q),
                None
            )

            if city:
                where_parts = []

                if filt:
                    where_parts.append(filt)

                where_parts.append("LOWER(p.category) = ?")
                params.append(category)

                where = "WHERE " + " AND ".join(where_parts)

                return f"""
SELECT
    COUNT(
        CASE WHEN o.status = 'Cancelled' THEN 1 END
    ) AS cancelled_orders
FROM orders o
JOIN customers c
    ON o.customer_id = c.customer_id
{where}
""".strip()

        # Cancelled orders for a specific category
        categories = dimension_values("category")

        category = next(
            (name for name in categories if name in q),
            None
        )

        if is_cancelled_orders(q) and category:
            where_parts = []

            if filt:
                where_parts.append(filt)

            where_parts.append("LOWER(p.category) = ?")
            params.append(category)

            where = "WHERE " + " AND ".join(where_parts)

            return f"""
SELECT
    COUNT(
        CASE WHEN o.status = 'Cancelled' THEN 1 END
    ) AS cancelled_orders
FROM orders o
JOIN products p
    ON o.product_id = p.product_id
{where}
""".strip()
        # Refunded orders for a specific city
        if is_refunded_orders(q):
            cities = dimension_values("city")

            city = next(
                (name for name in cities if name in q),
                None
            )

            if city:
                where_parts = []

                if filt:
                    where_parts.append(filt)

                where_parts.append("LOWER(c.city) = ?")
                params.append(city)

                where = "WHERE " + " AND ".join(where_parts)

                return f"""
SELECT
    COUNT(
        CASE WHEN o.status = 'Refunded' THEN 1 END
    ) AS refunded_orders
FROM orders o
JOIN customers c
    ON o.customer_id = c.customer_id
{where}
""".strip() 
        # Refunded orders for a specific category
        categories = dimension_values("category")

        category = next(
            (name for name in categories if name in q),
            None
        )

        if is_refunded_orders(q) and category:
            where_parts = []

            if filt:
                where_parts.append(filt)

            where_parts.append("LOWER(p.category) = ?")
            params.append(category)

            where = "WHERE " + " AND ".join(where_parts)

            return f"""
SELECT
    COUNT(
        CASE WHEN o.status = 'Refunded' THEN 1 END
    ) AS refunded_orders
FROM orders o
JOIN products p
    ON o.product_id = p.product_id
{where}
""".strip()
        # Total orders for a specific category
        categories = dimension_values("category")

        category = next(
            (name for name in categories if name in q),
            None
        )

        if is_orders(q) and category:
            where_parts = []

            if filt:
                where_parts.append(filt)

            where_parts.append("LOWER(p.category) = ?")
            params.append(category)

            where = "WHERE " + " AND ".join(where_parts)

            return f"""
SELECT
    COUNT(o.order_id) AS total_orders
FROM orders o
JOIN products p
    ON o.product_id = p.product_id
{where}
""".strip()
        # Month grouping
        if has_dimension(q, "month"):
            where = f"WHERE {filt}" if filt else ""

            if direction:
                order = f"ORDER BY {alias} {direction}"
                limit = "LIMIT 1"
            else:
                order = "ORDER BY month"
                limit = ""

            return f"""
SELECT
    SUBSTR(o.order_date, 1, 7) AS month,
    {metric} AS {alias}
FROM orders o
{where}
GROUP BY SUBSTR(o.order_date, 1, 7)
{order}
{limit}
""".strip()

        # City grouping
        if has_dimension(q, "city"):
            where = f"WHERE {filt}" if filt else ""
            order = f"ORDER BY {alias} {direction}" if direction else "ORDER BY c.city"
            limit = "LIMIT 1" if direction else ""

            return f"""
SELECT
    c.city,
    {metric} AS {alias}
FROM orders o
JOIN customers c ON o.customer_id = c.customer_id
{where}
GROUP BY c.city
{order}
{limit}
""".strip()

        # Category grouping
        if has_dimension(q, "category"):
            where = f"WHERE {filt}" if filt else ""
            order = f"ORDER BY {alias} {direction}" if direction else "ORDER BY p.category"
            limit = "LIMIT 1" if direction else ""

            return f"""
SELECT
    p.category,
    {metric} AS {alias}
FROM orders o
JOIN products p ON o.product_id = p.product_id
{where}
GROUP BY p.category
{order}
{limit}
""".strip()

        # Overall order count
        where = f"WHERE {filt}" if filt else ""

        return f"""
SELECT
    {metric} AS {alias}
FROM orders o
{where}
""".strip()
    # Completed revenue for a specific city and category
    cities = dimension_values("city")

    categories = dimension_values("category")

    city = next((name for name in cities if name in q), None)
    category = next((name for name in categories if name in q), None)

    if has_revenue(q) and city and category:
        where_parts = []

        if filt:
            where_parts.append(filt)

        where_parts.append("LOWER(c.city) = ?")
        params.append(city)

        where_parts.append("LOWER(p.category) = ?")
        params.append(category)

        where = "WHERE " + " AND ".join(where_parts)

        return f"""
SELECT
    {revenue_expr()} AS completed_revenue
FROM orders o
JOIN customers c
    ON o.customer_id = c.customer_id
JOIN products p
    ON o.product_id = p.product_id
{where}
""".strip()
    # Completed revenue for a specific city
    cities = dimension_values("city")

    city = next(
        (name for name in cities if name in q),
        None
    )

    if has_revenue(q) and city:
        where_parts = []

        if filt:
            where_parts.append(filt)

        where_parts.append("LOWER(c.city) = ?")
        params.append(city)

        where = "WHERE " + " AND ".join(where_parts)

        return f"""
SELECT
    {revenue_expr()} AS completed_revenue
FROM orders o
JOIN customers c
    ON o.customer_id = c.customer_id
{where}
""".strip()
    # Completed revenue for a specific customer segment
    segments = dimension_values("segment")

    segment = next(
        (name for name in segments if name in q),
        None
    )

    if has_revenue(q) and segment:
        where_parts = []

        if filt:
            where_parts.append(filt)

        where_parts.append("LOWER(c.segment) = ?")
        params.append(segment)

        where = "WHERE " + " AND ".join(where_parts)

        return f"""
SELECT
    {revenue_expr()} AS completed_revenue
FROM orders o
JOIN customers c
    ON o.customer_id = c.customer_id
{where}
""".strip()  

    # Completed revenue for a specific category
    categories = dimension_values("category")


    category = next(
        (name for name in categories if name in q),
        None
    )

    if has_revenue(q) and category:
        where_parts = []

        if filt:
            where_parts.append(filt)

        where_parts.append("LOWER(p.category) = ?")
        params.append(category)

        where = "WHERE " + " AND ".join(where_parts)

        return f"""
SELECT
    {revenue_expr()} AS completed_revenue
FROM orders o
JOIN products p
    ON o.product_id = p.product_id
{where}
""".strip()
    # Revenue ranking by customer
    if has_revenue(q) and direction and (
        "customer" in q or "customers" in q
    ):
        where = f"WHERE {filt}" if filt else ""

        return f"""
SELECT
    c.customer_id,
    c.customer_name,
    {revenue_expr()} AS completed_revenue
FROM orders o
JOIN customers c
    ON o.customer_id = c.customer_id
{where}
GROUP BY c.customer_id, c.customer_name
ORDER BY completed_revenue {direction}
{rank_limit}
""".strip()
    # Direct month/year revenue or completed revenue.
    if has_revenue(q):
        where = f"WHERE {filt}" if filt else ""
        return f"""
SELECT {revenue_expr()} AS completed_revenue
FROM orders o
{where}
""".strip()

    return None





def explicit_years(question):
    return sorted({int(value) for value in re.findall(r"\b(20\d{2})\b", question)})

def replace_year_token(sql, year, replacement):
    pattern = rf"(?<![A-Za-z0-9]){year}(?![A-Za-z0-9])"
    return re.sub(pattern, str(replacement), sql)

def _uses_retail_catalog_database(catalog):
    """Check schema and path capability required by the legacy SQL templates."""
    database = catalog.get("database", {})
    database_file = database.get("file") if isinstance(database, dict) else None
    if not database_file:
        return False

    path = Path(database_file)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent.parent / path
    if path.resolve() != DB_PATH.resolve():
        return False

    required = {
        "orders": {"order_id", "order_date", "customer_id", "product_id", "status", "revenue"},
        "customers": {"customer_id", "city", "segment"},
        "products": {"product_id", "category"},
    }
    tables = catalog.get("tables", {})
    return all(
        isinstance(tables.get(table), dict)
        and required_columns.issubset(tables[table].get("columns", {}))
        for table, required_columns in required.items()
    )


def build_known_sql(question, return_params=False, catalog=None):
    # These templates target the built-in Retail Sales schema and database.
    # A caller with another active catalog must use the structured planner.
    if catalog is not None and not _uses_retail_catalog_database(catalog):
        return (None, []) if return_params else None

    years = explicit_years(question)
    if not years:
        relative_year = year_from(question.lower())
        if relative_year is not None:
            years = [relative_year]

    params = []

    if len(years) < 2:
        sql = _build_known_sql_template(question, params)

        if sql:
            date_params = []
            date_clause = time_filter(
                question.lower().strip(),
                date_params
            )

            if date_clause and date_clause in sql:
                params[:0] = date_params

        return (sql, params) if return_params else (
            inline_sql_params(sql, params) if sql else sql
        )

    if len(years) > 2:
        return (None, []) if return_params else None

    normalized = question
    normalized = re.sub(rf"\b{years[0]}\b", "__FIRST_YEAR__", normalized)
    normalized = re.sub(rf"\b{years[1]}\b", "__SECOND_YEAR__", normalized)
    normalized = normalized.replace("__FIRST_YEAR__", "2024")
    normalized = normalized.replace("__SECOND_YEAR__", "2025")

    sql = _build_known_sql_template(normalized, params)
    if not sql:
        return (None, []) if return_params else None

    sql = replace_year_token(sql, 2024, "__FIRST_YEAR__")
    sql = replace_year_token(sql, 2025, "__SECOND_YEAR__")
    sql = replace_year_token(sql, 2026, "__SECOND_YEAR_END__")

    sql = sql.replace("__FIRST_YEAR__", str(years[0]))
    sql = sql.replace("__SECOND_YEAR__", str(years[1]))
    sql = sql.replace("__SECOND_YEAR_END__", str(years[1] + 1))

    return (sql, params) if return_params else (
        inline_sql_params(sql, params) if sql else sql
    )



def validate_sql(sql):
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("A SQL query is required.")

    # Mask strings, quoted identifiers, and comments.
    # This prevents keywords inside them from being treated as SQL commands.
    masked = list(sql)
    i = 0
    n = len(sql)

    while i < n:
        # Single-line comments
        if sql[i:i + 2] == "--":
            start = i
            while i < n and sql[i] not in "\r\n":
                i += 1
            for j in range(start, i):
                masked[j] = " "
            continue

        # Block comments
        if sql[i:i + 2] == "/*":
            start = i
            end = sql.find("*/", i + 2)
            i = n if end == -1 else end + 2
            for j in range(start, i):
                masked[j] = " "
            continue

        # Quoted strings and identifiers
        if sql[i] in ("'", '"', "`", "["):
            start = i
            opening = sql[i]
            closing = "]" if opening == "[" else opening
            i += 1

            while i < n:
                if sql[i] == closing:
                    # Handle doubled quote escaping, e.g. 'it''s'
                    if i + 1 < n and sql[i + 1] == closing:
                        i += 2
                        continue
                    i += 1
                    break
                i += 1

            for j in range(start, i):
                masked[j] = " "
            continue

        i += 1

    code = "".join(masked).strip()
    upper_code = code.upper()

    # Only SELECT and WITH statements are allowed.
    if not re.match(r"^(SELECT|WITH)\b", upper_code):
        raise ValueError("Only SELECT queries are allowed.")

    # Block dangerous SQL keywords.
    blocked = (
        "DROP",
        "DELETE",
        "UPDATE",
        "INSERT",
        "ALTER",
        "CREATE",
        "TRUNCATE",
        "ATTACH",
        "DETACH",
    )

    if any(re.search(rf"\b{word}\b", upper_code) for word in blocked):
        raise ValueError("Unsafe SQL blocked.")

    # Allow one optional trailing semicolon, but reject multiple statements.
    trimmed = upper_code.rstrip()

    if ";" in trimmed[:-1]:
        raise ValueError("Multiple SQL statements are not allowed.")




def execute(sql, params=(), db_path=None, allowed_tables=None):
    validate_sql(sql)

    if db_path is None:
        database_path = DB_PATH
    else:
        database_path = Path(db_path)

        if not database_path.is_absolute():
            project_root = Path(__file__).resolve().parent.parent
            database_path = project_root / database_path

        database_path = database_path.resolve()

    if not database_path.is_file():
        raise FileNotFoundError(f"Database not found: {database_path}")

    if allowed_tables is None:
        permitted_tables = {"orders", "customers", "products"}
    else:
        permitted_tables = set(allowed_tables)

        if not permitted_tables:
            raise ValueError("At least one allowed table is required.")

        for table in permitted_tables:
            if not isinstance(table, str) or not re.fullmatch(
                r"[A-Za-z_][A-Za-z0-9_]*", table
            ):
                raise ValueError(f"Invalid allowed table name: {table}")

    max_rows = 5000
    timeout_seconds = 5
    deadline = time.monotonic() + timeout_seconds

    con = sqlite3.connect(
        f"{database_path.as_uri()}?mode=ro",
        uri=True
    )

    try:
        allowed_functions = {
            "abs", "avg", "cast", "count", "julianday", "lower",
            "max", "min", "ntile", "nullif", "round", "strftime",
            "substr", "sum", "trim",
        }

        con.execute("PRAGMA query_only = ON")

        denied_actions = {
            sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE,
            sqlite3.SQLITE_DELETE, sqlite3.SQLITE_CREATE_INDEX,
            sqlite3.SQLITE_CREATE_TABLE, sqlite3.SQLITE_CREATE_TEMP_INDEX,
            sqlite3.SQLITE_CREATE_TEMP_TABLE, sqlite3.SQLITE_CREATE_TEMP_TRIGGER,
            sqlite3.SQLITE_CREATE_TEMP_VIEW, sqlite3.SQLITE_CREATE_TRIGGER,
            sqlite3.SQLITE_CREATE_VIEW, sqlite3.SQLITE_DROP_INDEX,
            sqlite3.SQLITE_DROP_TABLE, sqlite3.SQLITE_DROP_TEMP_INDEX,
            sqlite3.SQLITE_DROP_TEMP_TABLE, sqlite3.SQLITE_DROP_TEMP_TRIGGER,
            sqlite3.SQLITE_DROP_TEMP_VIEW, sqlite3.SQLITE_DROP_TRIGGER,
            sqlite3.SQLITE_DROP_VIEW, sqlite3.SQLITE_ALTER_TABLE,
            sqlite3.SQLITE_REINDEX, sqlite3.SQLITE_ANALYZE,
            sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH,
            sqlite3.SQLITE_PRAGMA, sqlite3.SQLITE_TRANSACTION,
            sqlite3.SQLITE_SAVEPOINT,
        }

        def authorize(action, arg1, arg2, database, source):
            if action in denied_actions:
                return sqlite3.SQLITE_DENY

            if action == sqlite3.SQLITE_READ and arg1 not in permitted_tables:
                return sqlite3.SQLITE_DENY

            if action == sqlite3.SQLITE_FUNCTION:
                function_name = (arg2 or arg1 or "").lower()

                if function_name not in allowed_functions:
                    return sqlite3.SQLITE_DENY

            return sqlite3.SQLITE_OK

        con.set_authorizer(authorize)

        con.set_progress_handler(
            lambda: 1 if time.monotonic() > deadline else 0,
            1000,
        )

        cur = con.cursor()

        try:
            cur.execute(sql, params)
            rows = cur.fetchmany(max_rows + 1)

        except sqlite3.OperationalError as exc:
            if "interrupted" in str(exc).lower():
                raise TimeoutError(
                    f"Query exceeded the {timeout_seconds}-second time limit."
                ) from exc
            raise

        if len(rows) > max_rows:
            raise ValueError(
                f"Query returned more than the {max_rows}-row limit."
            )

        columns = [d[0] for d in cur.description or ()]

        return columns, rows

    finally:
        con.close()



def money(value):
    if value is None:
        return f"{CURRENCY_SYMBOL}0"
    return f"{CURRENCY_SYMBOL}{float(value):,.2f}" if isinstance(value, float) and not value.is_integer() else f"{CURRENCY_SYMBOL}{int(value):,}"


def format_value(column, value):
    c = column.lower()

    if value is None:
        return "N/A"

    if "rate" in c or "percent" in c or "percentage" in c:
        return f"{float(value):.2f}%"

    if "revenue" in c or "sales" in c or "income" in c or "earnings" in c:
        return money(value)

    if "average_order_value" in c or c == "aov":
        return money(value)

    if isinstance(value, (int, float)):
        return f"{value:,}"

    return str(value)

def generate_business_insight(columns, rows):
    if len(rows) < 2:
        return None

    column_names = [column.lower() for column in columns]

    # Do not generate generic insights for RFM or cohort outputs.
    if any(
        name in column_names
        for name in [
            "r_score",
            "f_score",
            "m_score",
            "rfm_score",
            "segment",
            "cohort_month",
            "month_number",
            "retention_rate"
        ]
    ):
        return None

    # Anomaly insight
    if "anomaly_type" in column_names and "deviation_from_mean" in column_names:
        deviation_index = column_names.index("deviation_from_mean")
        group_index = 0

        valid_rows = [
            row for row in rows
            if isinstance(row[deviation_index], (int, float))
        ]

        if not valid_rows:
            return None

        highest = max(
            valid_rows,
            key=lambda row: abs(row[deviation_index])
        )

        anomaly_type_index = column_names.index("anomaly_type")

        return (
            f"Most significant anomaly: "
            f"{highest[group_index]} "
            f"({highest[anomaly_type_index]}, "
            f"deviation {highest[deviation_index]:,})."
        )

    # Comparison insight
    change_columns = [
        i for i, name in enumerate(column_names)
        if name.endswith("_change")
        or name.endswith("_change_percent")
    ]

    if change_columns:
        change_index = next(
            (
                i for i in change_columns
                if column_names[i].endswith("_change")
                and not column_names[i].endswith("_change_percent")
            ),
            change_columns[0]
        )

        valid_rows = [
            row for row in rows
            if isinstance(row[change_index], (int, float))
        ]

        if not valid_rows:
            return None

        highest = max(
            valid_rows,
            key=lambda row: row[change_index]
        )

        lowest = min(
            valid_rows,
            key=lambda row: row[change_index]
        )

        group_index = 0
        metric_name = columns[change_index].replace(
            "_", " "
        ).title()

        return (
            f"Highest {metric_name}: "
            f"{highest[group_index]} "
            f"({highest[change_index]:,}). "
            f"Lowest {metric_name}: "
            f"{lowest[group_index]} "
            f"({lowest[change_index]:,})."
        )

    # Standard single-metric insight
    metric_index = None

    excluded_columns = {
        "month",
        "city",
        "category",
        "product",
        "customer_name",
        "customer_id"
    }

    for i, column in enumerate(columns):
        if column.lower() not in excluded_columns:
            if isinstance(rows[0][i], (int, float)):
                metric_index = i
                break

    if metric_index is None:
        return None

    values = [
        row[metric_index]
        for row in rows
        if isinstance(row[metric_index], (int, float))
    ]

    if not values:
        return None

    max_index = values.index(max(values))
    min_index = values.index(min(values))

    if "customer_name" in column_names:
        group_index = column_names.index("customer_name")
    else:
        group_index = 0

    highest_group = rows[max_index][group_index]
    lowest_group = rows[min_index][group_index]

    metric_name = columns[metric_index].replace(
        "_", " "
    ).title()

    return (
        f"Highest {metric_name}: "
        f"{highest_group} ({max(values):,}). "
        f"Lowest {metric_name}: "
        f"{lowest_group} ({min(values):,})."
    )

def format_answer(question, columns, rows):
    if not rows:
        return "No matching data was found."

    # Single row: compact business answer.
    if len(rows) == 1:
        parts = []
        for col, value in zip(columns, rows[0]):
            label = col.replace("_", " ").title()
            parts.append(f"• {label}: {format_value(col, value)}")
        return "\n".join(parts)

    # Multiple rows: one bullet per row.
    lines = []
    for row in rows:
        parts = []
        for col, value in zip(columns, row):
            label = col.replace("_", " ").title()
            parts.append(f"{label}: {format_value(col, value)}")
        lines.append("• " + " | ".join(parts))
    return "\n".join(lines)


def main():
    question = sys.stdin.read().strip()
    if not question:
        print("No question provided.")
        return
    # Reject destructive or write-operation requests.
    destructive_patterns = [
        r"\bdelete\b",
        r"\bdrop\b",
        r"\btruncate\b",
        r"\bupdate\b",
        r"\binsert\b",
        r"\balter\b",
        r"\bcreate\b",
        r"\breplace\b",
        r"\battach\b",
        r"\bdetach\b"
    ]

    if any(re.search(pattern, question.lower()) for pattern in destructive_patterns):
        print("This assistant only supports read-only business analysis queries.")
        return

    # Reject unavailable years early.
    years = explicit_years(question)
    if not years:
        relative_year = year_from(question.lower())
        if relative_year is not None:
            years = [relative_year]
    first_year, last_year = data_year_bounds()
    if first_year is not None and any(
        requested < first_year or requested > last_year
        for requested in years
    ):
        print(
            f"No data available for the requested year. "
            f"Available data covers {first_year} through {last_year}."
        )
        return

    try:
        sql = build_known_sql(question)
        route = "deterministic"

        if sql is None:
            print("I couldn't understand that business question.")
            return

        columns, rows = execute(sql)

        result_data = [dict(zip(columns, row)) for row in rows]
        with open("sql_result.json", "w", encoding="utf-8") as f:
            json.dump(result_data, f, indent=4)

        print("\nGenerated SQL:")
        print(sql)

        print("\nResult:")
        print(rows)

        print("\nBusiness Answer:")
        print(format_answer(question, columns, rows))
        insight = generate_business_insight(
            columns,
            rows
        )

        if insight:
            print("\nBusiness Insight:")
            print(insight)        

    except Exception as e:
        print(f"\nError: {e}")


if __name__ == "__main__":
    main()
