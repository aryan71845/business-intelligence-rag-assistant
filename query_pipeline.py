"""In-process query orchestration with structured results for the UI/API."""

from dataclasses import asdict, dataclass
import json
import re
import sqlite3
from typing import Any
import os
from ingestion.semantic_clarification import get_semantic_clarifications

from sql.text_to_sql import (
    build_known_sql,
    data_year_bounds,
    dimension_values,
    execute,
    format_answer,
    generate_business_insight,
)
from sql.query_plan import (
    build_query_plan_schema,
    build_query_plan_prompt,
    validate_query_plan,
)
from sql.plan_compiler import compile_query_plan
from catalog.catalog_loader import load_catalog
from llm_provider import generate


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
    plan: dict[str, Any] | None = None
    clarification_requests: list[dict[str, Any]] | None = None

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



def route_question(question: str, catalog=None) -> str:
    """Route questions using the active dataset's catalog."""

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Enter a question.")

    if catalog is None:
        catalog = load_catalog()

    q = question.lower().strip()

    has_definition_phrase = any(
        phrase in q
        for phrase in (
            "what is",
            "what does",
            "meaning",
            "definition",
            "explain",
        )
    )

    has_period = (
        any(
            re.search(pattern, q)
            for pattern in (
                r"\b20\d{2}\b",
                r"\b(?:in|for|during)\s+(?:"
                + "|".join(MONTHS)
                + r")\b",
                r"\b(?:last|this|previous)\s+(?:year|quarter|month)\b",
                r"\bq[1-4]\b",
            )
        )
        or any(month in q for month in MONTHS)
        or any(
            term in q
            for term in ("monthly", "by month", "each month")
        )
    )

    catalog_terms = set()

    for table_name, table in catalog["tables"].items():
        catalog_terms.add(table_name.replace("_", " "))

        for column_name in table["columns"]:
            catalog_terms.add(column_name.replace("_", " "))

    for section in ("metrics", "dimensions", "filters"):
        catalog_terms.update(
            name.replace("_", " ")
            for name in catalog.get(section, {})
        )

    has_catalog_term = any(
        term in q
        for term in catalog_terms
        if len(term) >= 3
    )

    dimension_names = {
        name.replace("_", " ")
        for name in catalog.get("dimensions", {})
    }

    has_dimension_filter = any(
        re.search(
            rf"\b(?:by|per|across|grouped by|for each)\s+"
            rf"{re.escape(name)}\b",
            q,
        )
        for name in dimension_names
    )

    has_aggregation_intent = any(
        re.search(
            rf"\b{re.escape(term)}\b",
            q
        )
        for term in (
            "total",
            "sum",
            "count",
            "average",
            "avg",
            "calculate",
            "how many",
            "highest",
            "lowest",
            "top",
            "compare",
        )
        if not (
            term in ("average", "avg")
            and "average order value" in q
        )
    )

    if (
        has_definition_phrase
        and (has_catalog_term or any(
            term in q for term in DEFINITION_TERMS
        ))
        and not has_period
        and not has_dimension_filter
        and not has_aggregation_intent
    ):
        return "RAG"

    if any(term in q for term in RAG_KEYWORDS) and any(
        term in q for term in SQL_KEYWORDS
    ):
        return "SQL + RAG"

    if has_catalog_term:
        return "SQL"

    if "rfm" in q or any(
        term in q for term in SQL_KEYWORDS
    ):
        return "SQL"

    return "FALLBACK"



def analyze_question(
    question: str,
    provider: str | None = None,
    catalog_path=None,
    catalog=None,
) -> QueryResult:
    """Run the selected route and return values rather than console text/files."""

    custom_catalog = catalog is not None

    if catalog is None:
        catalog = load_catalog(catalog_path)
    if re.search(
        r"\bignore\b.*\binstructions?\b"
        r"|\b(?:drop|delete|update|insert|alter|truncate)\s+(?:table|database|into|from)\b",
        question,
        flags=re.IGNORECASE,
    ):
        return QueryResult(
            route="FALLBACK",
            answer="I can only answer business-analysis questions. Database modification and instruction-manipulation requests are not supported.",
        )

    route = route_question(question, catalog=catalog)

    if route == "FALLBACK":
        return QueryResult(
            route=route,
            answer=("I can answer questions about the business data, metrics, "
                    "definitions, and visualizations available in this project."),
        )

    if route == "RAG":
        from rag.rag_engine import ask_rag

        return QueryResult(route=route, answer=ask_rag(question, provider=provider))

    requested_years = sorted({
        int(year)
        for year in re.findall(r"\b20\d{2}\b", question)
    })

    if custom_catalog or catalog.get("dataset_id") == "hr_analytics":
        first_year, last_year = None, None
    else:
        first_year, last_year = data_year_bounds()
    is_year_comparison = any(
        term in question.lower()
        for term in ("compare", "comparison", "compared", "versus", " vs ")
    )

    if is_year_comparison and len(requested_years) > 2:
        return QueryResult(
            route=route,
            answer="Comparisons involving more than two years are not currently supported. Please compare two years at a time."
        )
    if first_year is not None and any(year < first_year or year > last_year for year in requested_years):
        return QueryResult(
            route=route,
            answer=f"No data is available for the requested year. Available data covers {first_year} through {last_year}.",
        )
    if (
        not custom_catalog
        and catalog.get("dataset_id") != "hr_analytics"
    ):
        city_match = re.search(
            r"\bcity\s+(?:named|called)\s+([a-z][a-z'-]*(?:\s+[a-z][a-z'-]*){0,2}?)(?=\s+(?:in|for|during|with|by)\b|[?.!,]|$)",
            question,
            flags=re.IGNORECASE,
        )

        if city_match:
            requested_city = city_match.group(1).strip().lower()
            available_cities = dimension_values("city")

            if requested_city not in available_cities:
                return QueryResult(
                    route=route,
                    answer=(
                        f"'{requested_city.title()}' is not an available city. "
                        f"Available cities: {', '.join(city.title() for city in available_cities)}."
                    ),
                )

        category_match = re.search(
            r"\bcategory\s+(?:named|called)\s+([a-z][a-z'-]*(?:\s+[a-z][a-z'-]*){0,2}?)(?=\s+(?:in|for|during|with|by)\b|[?.!,]|$)",
            question,
            flags=re.IGNORECASE,
        )

        if category_match:
            requested_category = category_match.group(1).strip().lower()
            available_categories = dimension_values("category")

            if requested_category not in available_categories:
                return QueryResult(
                    route=route,
                    answer=(
                        f"'{requested_category.title()}' is not an available category. "
                        f"Available categories: {', '.join(category.title() for category in available_categories)}."
                    ),
                )
    is_hr = catalog.get("dataset_id") == "hr_analytics"

    sql = None
    params = ()
    sql_method = "rules"

    if not is_hr and not custom_catalog:
        known_sql_result = build_known_sql(question, return_params=True)

        if isinstance(known_sql_result, tuple):
            sql, params = known_sql_result
        else:
            sql, params = known_sql_result, ()

        if sql:
            from sql.llm_text_to_sql import validate_question_filters

            try:
                validate_question_filters(question, sql)
            except ValueError:
                sql = None
                params = ()

    if not sql:
        try:
            prompt = build_query_plan_prompt(question, catalog=catalog)

            provider_name = (
                provider or os.getenv("LLM_PROVIDER", "ollama")
            ).strip().lower()

            raw_plan = generate(
                prompt,
                provider=provider_name,
                format=(
                    build_query_plan_schema(catalog)
                    if provider_name == "ollama"
                    else None
                ),
            )

            plan = json.loads(raw_plan)
            plan = validate_query_plan(question, plan, catalog=catalog)

            if custom_catalog:
                clarification_requests = get_semantic_clarifications(
                    plan,
                    catalog,
                )

                if clarification_requests:
                    return QueryResult(
                        route=route,
                        answer=(
                            "I need you to confirm the meaning of "
                            "some columns before running this analysis."
                        ),
                        plan=plan,
                        clarification_requests=clarification_requests,
                        sql_method="structured_plan",
                    )

            sql, params = compile_query_plan(plan, catalog=catalog)
            sql_method = "structured_plan"

        except (RuntimeError, ValueError, TypeError) as exc:
            import traceback
            print("STRUCTURED PLAN ERROR:")
            traceback.print_exc()
            return QueryResult(
                route=route,
                answer=(
                    "I couldn't safely build a query for that question. "
                    "Try rephrasing it with a clear metric and time period."
                ),
            )

    try:
        if custom_catalog or catalog.get("dataset_id") == "hr_analytics":
            database_path = catalog["database"]["file"]
            allowed_tables = set(catalog["tables"].keys())

            columns, raw_rows = execute(
                sql,
                params,
                db_path=database_path,
                allowed_tables=allowed_tables,
            )
        else:
            columns, raw_rows = execute(sql, params)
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
