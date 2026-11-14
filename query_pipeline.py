"""In-process query orchestration with structured results for the UI/API."""

from dataclasses import asdict, dataclass
import re
import sqlite3
from typing import Any

from sql.text_to_sql import (
    build_known_sql,
    data_year_bounds,
    dimension_values,
    execute,
    format_answer,
    generate_business_insight,
)


@dataclass
class QueryResult:
    route: str
    answer: str
    sql: str | None = None
    columns: list[str] | None = None
    rows: list[list[Any]] | None = None
    insight: str | None = None
    chart_spec: dict[str, Any] | None = None
    sql_method: str | None = None

    def to_dict(self):
        return asdict(self)


SQL_KEYWORDS = (
    "revenue", "sales", "earnings", "income", "money", "earned", "earn",
    "generated", "generate", "made", "orders", "order", "cancellation",
    "refund", "average order value", "aov", "cancellation rate",
    "refund rate", "business performance", "performance", "city", "product",
    "category", "customer", "customers", "trend", "trends", "cohort",
    "date range", "march", "january", "february", "units", "quantity",
    "sold", "price",
)
RAG_KEYWORDS = ("definition", "meaning", "explain", "what does it mean", "mean")
DEFINITION_TERMS = (
    "revenue", "total orders", "completed orders", "cancellation rate",
    "refund rate", "average order value", "aov", "order status", "completed",
    "cancelled", "refunded", "time period", "year", "quarter", "month",
    "dimension", "city", "product category", "customer segment", "ranking",
    "top-n", "top n", "growth", "absolute change", "percentage change",
    "business performance", "performance comparison", "data availability",
    "analytical limitation", "business interpretation", "trend", "kpi", "yoy",
    "mom", "segmentation", "rfm", "cohort", "anomaly", "business insight",
)
MONTHS = (
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
)


def route_question(question: str) -> str:
    """Route a question without launching a subprocess."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Enter a question.")

    q = question.lower().strip()
    definition = any(phrase in q for phrase in (
        "what is", "what does", "meaning", "definition", "explain"
    )) and any(term in q for term in DEFINITION_TERMS)
    has_period = (
        any(re.search(pattern, q) for pattern in (
            r"\b20\d{2}\b",
            r"\b(?:in|for|during)\s+(?:" + "|".join(MONTHS) + r")\b",
            r"\b(?:last|this|previous)\s+(?:year|quarter|month)\b",
            r"\bq[1-4]\b",
        )) or any(month in q for month in MONTHS)
        or any(term in q for term in ("monthly", "by month", "each month"))
    )
    is_customer_id = re.search(r"\bcustomer[_\s]?\d+\b", q)
    has_dimension_filter = False
    if definition:
        has_dimension_filter = any(
            re.search(rf"\b{re.escape(value.lower())}\b", q)
            for dimension in ("city", "category", "segment")
            for value in dimension_values(dimension)
        ) or any(
            phrase in q for phrase in (
                "by city", "by category", "by segment",
                "for each city", "for each category",
            )
        )

    if definition and not has_period and not is_customer_id and not has_dimension_filter:
        return "RAG"
    if any(term in q for term in RAG_KEYWORDS) and any(term in q for term in SQL_KEYWORDS):
        return "SQL + RAG"
    if "rfm" in q or any(term in q for term in SQL_KEYWORDS):
        return "SQL"
    return "FALLBACK"


def analyze_question(question: str, provider: str | None = None) -> QueryResult:
    """Run the selected route and return values rather than console text/files."""
    route = route_question(question)

    if route == "FALLBACK":
        return QueryResult(
            route=route,
            answer=("I can answer questions about the business data, metrics, "
                    "definitions, and visualizations available in this project."),
        )

    if route == "RAG":
        from rag.rag_engine import ask_rag

        return QueryResult(route=route, answer=ask_rag(question, provider=provider))

    requested_years = sorted({int(year) for year in re.findall(r"\b20\d{2}\b", question)})
    first_year, last_year = data_year_bounds()
    if first_year is not None and any(year < first_year or year > last_year for year in requested_years):
        return QueryResult(
            route=route,
            answer=f"No data is available for the requested year. Available data covers {first_year} through {last_year}.",
        )

    sql = build_known_sql(question)
    sql_method = "rules"
    if sql:
        from sql.llm_text_to_sql import validate_question_filters

        try:
            validate_question_filters(question, sql)
        except ValueError:
            sql = None
    if not sql:
        try:
            from sql.llm_text_to_sql import generate_sql

            sql = generate_sql(question, provider=provider)
            sql_method = "llm"
        except (RuntimeError, ValueError):
            return QueryResult(
                route=route,
                answer=("I couldn't safely build a query for that question. "
                        "Try rephrasing it with a clear metric and time period."),
            )

    try:
        columns, raw_rows = execute(sql)
    except (sqlite3.Error, TimeoutError, ValueError):
        return QueryResult(
            route=route,
            answer=("I couldn't safely run that analysis. "
                    "Try a narrower question or a shorter time period."),
            sql_method=sql_method,
        )
    rows = [list(row) for row in raw_rows]
    answer = format_answer(question, columns, rows)
    insight = generate_business_insight(columns, rows)

    # Keep the verified SQL answer deterministic. For hybrid requests, add a
    # document-grounded explanation only when the user explicitly asks for one.
    if route == "SQL + RAG" and any(word in question.lower() for word in RAG_KEYWORDS):
        from rag.rag_engine import ask_rag

        document_answer = ask_rag(question, provider=provider)
        if document_answer and document_answer not in answer:
            answer = f"{answer}\n\n{document_answer}"

    return QueryResult(
        route=route,
        answer=answer,
        sql=sql,
        columns=columns,
        rows=rows,
        insight=insight,
        chart_spec=_chart_spec(columns, question),
        sql_method=sql_method,
    )


def _chart_spec(columns: list[str], question: str) -> dict[str, Any] | None:
    year_columns: dict[str, list[tuple[str, str]]] = {}
    for column in columns:
        match = re.fullmatch(r"(.+?)_(20\d{2})", column.lower())
        if match:
            metric, year = match.groups()
            year_columns.setdefault(metric, []).append((year, column))

    comparable = {
        metric: sorted(values)
        for metric, values in year_columns.items()
        if len(values) >= 2
    }
    if comparable:
        question_lower = question.lower()
        preferred = next((metric for metric in comparable if (
            (metric == "aov" and ("aov" in question_lower or "average order value" in question_lower))
            or ("revenue" in metric and "revenue" in question_lower)
            or ("cancellation" in metric and "cancellation" in question_lower)
            or ("refund" in metric and "refund" in question_lower)
        )), None)
        metric = preferred or max(comparable, key=lambda name: len(comparable[name]))
        period_column = next((
            column for column in columns
            if column not in {name for values in comparable.values() for _, name in values}
            and not re.search(r"_(?:change|percent)$", column.lower())
        ), None)
        years_and_columns = comparable[metric]
        return {
            "type": "comparison",
            "metric": metric,
            "x": period_column,
            "labels": [year for year, _ in years_and_columns],
            "columns": [column for _, column in years_and_columns],
        }

    if not columns or not any(word in question.lower() for word in (
        "chart", "graph", "plot", "visualize", "monthly", "by city", "by category",
    )):
        return None
    numeric_hint = next((c for c in columns if any(
        word in c.lower() for word in ("revenue", "aov", "count", "rate", "orders")
    )), None)
    if not numeric_hint or len(columns) < 2:
        return None
    return {"type": "line" if "month" in columns[0].lower() else "bar",
            "x": columns[0], "y": numeric_hint}
