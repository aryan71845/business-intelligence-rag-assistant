"""In-process query orchestration with structured results for the UI/API."""

from dataclasses import asdict, dataclass
import json
import re
import sqlite3
from typing import Any
import os
from pathlib import Path
from ingestion.semantic_clarification import get_semantic_clarifications

from sql.text_to_sql import (
    DB_PATH,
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
    sanitize_query_plan_filters,
    validate_query_plan,
)
from sql.plan_compiler import compile_query_plan
from catalog.catalog_loader import load_catalog
from llm_provider import generate, record_plan_validation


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
    failure_stage: str | None = None

    def to_dict(self):
        return asdict(self)


def _catalog_database_path(catalog):
    """Resolve the SQLite database declared by the active catalog."""
    database = catalog.get("database", {})
    database_file = database.get("file") if isinstance(database, dict) else None
    if not database_file:
        raise ValueError("Dataset database path is missing.")

    path = Path(database_file)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    return path.resolve()


def _catalog_date_column(catalog):
    """Return a configured date column that can support a year-range check."""
    preferred = catalog.get("default_settings", {}).get("default_date_column")
    tables = catalog.get("tables", {})
    if preferred:
        for table_name, table in tables.items():
            if preferred in table.get("columns", {}):
                return table_name, preferred

    for definition in catalog.get("date_columns", {}).values():
        if isinstance(definition, dict):
            return definition.get("table"), definition.get("column")

    for dimension in catalog.get("dimensions", {}).values():
        if isinstance(dimension, dict) and dimension.get("transform") in {
            "year", "year_month", "quarter"
        }:
            return dimension.get("table"), dimension.get("column")
    return None


def _catalog_year_bounds(catalog):
    """Get date bounds from the active catalog's database when configured."""
    date_column = _catalog_date_column(catalog)
    if date_column is None:
        return None, None

    table, column = date_column
    identifier = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
    if not all(
        isinstance(value, str) and identifier.fullmatch(value)
        for value in (table, column)
    ):
        return None, None

    database_path = _catalog_database_path(catalog)
    if database_path == DB_PATH.resolve():
        return data_year_bounds()

    con = sqlite3.connect(f"{database_path.as_uri()}?mode=ro", uri=True)
    try:
        start, end = con.execute(
            f"SELECT MIN({column}), MAX({column}) FROM {table}"
        ).fetchone()
    finally:
        con.close()
    if not start or not end or len(start) < 4 or len(end) < 4:
        return None, None
    try:
        return int(start[:4]), int(end[:4])
    except (TypeError, ValueError):
        return None, None


def _supports_legacy_sql(catalog):
    """Detect the built-in rules engine's schema and database capability."""
    required_columns = {
        "orders": {"order_id", "order_date", "customer_id", "product_id", "status", "revenue"},
        "customers": {"customer_id", "city", "segment"},
        "products": {"product_id", "category"},
    }
    tables = catalog.get("tables", {})
    if any(
        not isinstance(tables.get(name), dict)
        or not columns.issubset(tables[name].get("columns", {}))
        for name, columns in required_columns.items()
    ):
        return False
    if not set(catalog.get("filters", {})).issubset(
        {"city", "category", "segment", "status", "customer_name"}
    ):
        return False
    try:
        return _catalog_database_path(catalog) == DB_PATH.resolve()
    except (TypeError, ValueError):
        return False


def _safe_record_plan_validation(result, error_type=None):
    """Record plan validation best-effort; diagnostics must not block queries."""
    try:
        record_plan_validation(result, error_type=error_type)
    except Exception:
        pass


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

    # A catalog field with a numeric type is a measure candidate. Metric
    # definitions can also expose their underlying numeric column. This lets
    # questions phrased as "what is the average ..." reach SQL while keeping
    # explicit requests to explain a metric routed to RAG.
    numeric_measure_terms = set()
    for table in catalog.get("tables", {}).values():
        for column, column_type in table.get("columns", {}).items():
            if str(column_type).lower() in {"number", "numeric", "integer", "real", "float", "decimal"}:
                numeric_measure_terms.add(column.replace("_", " "))
    for name, metric in catalog.get("metrics", {}).items():
        if isinstance(metric, dict):
            column = metric.get("column")
            table_name = metric.get("table")
            column_type = (
                catalog.get("tables", {}).get(table_name, {})
                .get("columns", {}).get(column)
            )
            if column and (
                column_type is None
                or str(column_type).lower() in {
                    "number", "numeric", "integer", "real", "float", "decimal"
                }
            ):
                numeric_measure_terms.add(column.replace("_", " "))

    has_numeric_measure = any(
        re.search(rf"\b{re.escape(term)}\b", q)
        for term in numeric_measure_terms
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

    explicit_definition_request = any(
        phrase in q
        for phrase in ("what does", "meaning", "definition", "explain")
    )
    numeric_aggregate_request = (
        has_aggregation_intent
        and has_numeric_measure
        and not explicit_definition_request
    )

    dataset_id = catalog.get("dataset_id")

    catalog_driven = dataset_id not in {
        "sample_business_dataset",
        "hr_analytics",
    }

    # A definition question about a known catalog metric or field
    # should use RAG, even when its name contains "total".
    if (
        has_definition_phrase
        and has_catalog_term
        and not has_period
        and not has_dimension_filter
        and not numeric_aggregate_request
    ):
        return "RAG"

    # Custom datasets must be routed using their own catalog,
    # not business keywords belonging to another dataset.
    if catalog_driven:
        if has_catalog_term and any(
            term in q for term in RAG_KEYWORDS
        ):
            return "SQL + RAG"

        if has_catalog_term:
            return "SQL"

        return "FALLBACK"

    # Preserve existing routing for the built-in datasets.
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


def _available_catalog_options(catalog):
    """Build a concise list of fields supported by the active dataset."""
    sections = (
        ("metrics", "Metrics"),
        ("dimensions", "Dimensions"),
        ("filters", "Filters"),
    )

    available = []

    for key, label in sections:
        values = catalog.get(key, {})
        if isinstance(values, dict) and values:
            names = ", ".join(
                name.replace("_", " ").title()
                for name in sorted(values)
            )
            available.append(f"{label}: {names}")

    if not available:
        return "No catalog metrics, dimensions, or filters are configured."

    return "Available fields in this dataset:\n" + "\n".join(available)


def _date_role_clarification(question, catalog):
    """Ask which date field to use when a time-based question is ambiguous."""
    temporal_intent = re.search(
        r"\b(?:trend|trends|over time|monthly|annually|yearly|"
        r"quarterly|by month|by year|by quarter|month over month|"
        r"year over year|time series)\b",
        question,
        flags=re.IGNORECASE,
    )

    if not temporal_intent:
        return []

    date_columns = []

    for table_name, table in catalog.get("tables", {}).items():
        for column_name, column_type in table.get("columns", {}).items():
            if str(column_type).lower() in {
                "date", "datetime", "timestamp"
            }:
                date_columns.append({
                    "table": table_name,
                    "column": column_name,
                    "label": column_name.replace("_", " ").title(),
                })

    if len(date_columns) <= 1:
        return []

    question_lower = question.lower()

    explicitly_named = [
        item for item in date_columns
        if re.search(
            rf"\b{re.escape(item['column'].replace('_', ' '))}\b",
            question_lower,
        )
    ]

    if explicitly_named:
        return []

    return [{
        "type": "date_role",
        "question": "Which date field should I use for this analysis?",
        "options": date_columns,
    }]


def analyze_question(
    question: str,
    provider: str | None = None,
    catalog_path=None,
    catalog=None,
    selected_date_role=None,
) -> QueryResult:
    """Run the selected route and return values rather than console text/files."""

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

    # Forecasting and future prediction are not supported.
    forecast_pattern = (
        r"\b(?:forecast(?:ing)?|predict(?:ion|ions|ive|ed|ing)?|"
        r"project(?:ion|ions|ed|ing)?)\b"
    )
    historical_forecast_pattern = (
        r"\b(?:accuracy|accuracies|error|errors|variance|"
        r"historical|historically|actual\s+vs\.?\s+forecast)\b"
    )

    if (
        re.search(forecast_pattern, question, flags=re.IGNORECASE)
        and not re.search(
            historical_forecast_pattern,
            question,
            flags=re.IGNORECASE,
        )
    ):
        return QueryResult(
            route="FALLBACK",
            answer=(
                "Forecasting and future predictions are not currently "
                "supported. I can analyze historical data and explain "
                "trends using the available dataset."
            ),
            failure_stage="routing",
        )

    failure_stage = "routing"
    route = route_question(question, catalog=catalog)

    date_clarifications = []

    if selected_date_role is None:
        date_clarifications = _date_role_clarification(
            question,
            catalog,
        )

    if date_clarifications:
        return QueryResult(
            route=route,
            answer="Which date field should I use for this analysis?",
            clarification_requests=date_clarifications,
            failure_stage="clarification",
        )

    if route == "FALLBACK":
        return QueryResult(
            route=route,
            answer=(
                "I couldn't match your question to the active dataset. "
                "Please try asking about one of these available fields.\n\n"
                + _available_catalog_options(catalog)
            ),
            failure_stage="routing",
        )

    if route == "RAG":
        from rag.rag_engine import ask_rag

        return QueryResult(route=route, answer=ask_rag(question, provider=provider))

    requested_years = sorted({
        int(year)
        for year in re.findall(r"\b20\d{2}\b", question)
    })

    first_year, last_year = _catalog_year_bounds(catalog)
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
    # Validate explicitly named ordinary dimensions against the active dataset.
    # Date dimensions are transformed groupings and do not have categorical values.
    for dimension, definition in catalog.get("dimensions", {}).items():
        if not isinstance(definition, dict) or definition.get("transform") is not None:
            continue
        dimension_label = dimension.replace("_", " ")
        match = re.search(
            rf"\b{re.escape(dimension_label)}\s+(?:named|called)\s+"
            r"([a-z][a-z0-9'-]*(?:\s+[a-z][a-z0-9'-]*){0,4}?)"
            r"(?=\s+(?:in|for|during|with|by|and)\b|[?.!,]|$)",
            question,
            flags=re.IGNORECASE,
        )
        if not match:
            continue

        requested_value = match.group(1).strip().lower()
        available_values = dimension_values(dimension, catalog=catalog)
        if requested_value not in available_values:
            label = dimension_label
            return QueryResult(
                route=route,
                answer=(
                    f"'{match.group(1).strip()}' is not an available {label}. "
                    f"Available {label}s: "
                    f"{', '.join(value.title() for value in available_values)}."
                ),
            )
    sql = None
    params = ()
    sql_method = "rules"
    plan = None

    if _supports_legacy_sql(catalog):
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
        sql_method = "structured_plan"
        try:
            failure_stage = "plan_generation"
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

            failure_stage = "plan_validation"

            try:
                plan = json.loads(raw_plan)
            except Exception:
                _safe_record_plan_validation("not_validated")
                raise

            try:
                plan = sanitize_query_plan_filters(
                    question, plan, catalog=catalog
                )
                plan = validate_query_plan(
                    question,
                    plan,
                    catalog=catalog,
                    selected_date_role=selected_date_role,
                )
            except Exception as exc:
                _safe_record_plan_validation("failed", type(exc).__name__)
                raise
            _safe_record_plan_validation("passed")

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

            failure_stage = "compile"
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
                plan=plan,
                sql_method=sql_method,
                failure_stage=failure_stage,
            )

    failure_stage = "sql_execution"

    try:
        columns, raw_rows = execute(
            sql,
            params,
            db_path=str(_catalog_database_path(catalog)),
            allowed_tables=set(catalog.get("tables", {})),
        )
    except (sqlite3.Error, TimeoutError, ValueError) as exc:
        import traceback

        print("\n========== SQL EXECUTION ERROR ==========")
        print(f"Error type: {type(exc).__name__}")
        print(f"Error message: {exc}")
        traceback.print_exc()
        print("=========================================\n")

        return QueryResult(
            route=route,
            answer=("I couldn't safely run that analysis. "
                    "Try a narrower question or a shorter time period."),
            sql_method=sql_method,
            plan=plan,
            failure_stage=failure_stage,
        )
    rows = [list(row) for row in raw_rows]

    if not rows:
        failure_stage = "empty_result"
    else:
        failure_stage = None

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
        chart_spec=_chart_spec(columns, question, rows),
        failure_stage=failure_stage,
        sql_method=sql_method,
        plan=plan,
    )


def _chart_spec(
    columns: list[str],
    question: str,
    rows: list[list[Any]] | None = None,
) -> dict[str, Any] | None:

    if not columns or not rows:
        return None

    def is_numeric(value):
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    numeric_columns = [
        i for i in range(len(columns))
        if any(
            len(row) > i and is_numeric(row[i])
            for row in rows
        )
    ]

    if not numeric_columns:
        return None

    # Detect comparisons using year-suffixed numeric result columns.
    year_columns = {}

    for index, column in enumerate(columns):
        match = re.fullmatch(r"(.+?)_(20\d{2})", column.lower())

        if match and index in numeric_columns:
            metric, year = match.groups()
            year_columns.setdefault(metric, []).append((year, column))

    comparable = {
        metric: sorted(values)
        for metric, values in year_columns.items()
        if len(values) >= 2
    }

    if comparable:
        metric = max(comparable, key=lambda name: len(comparable[name]))
        excluded = {
            column
            for values in comparable.values()
            for _, column in values
        }

        period_column = next(
            (column for column in columns if column not in excluded),
            None,
        )

        values = comparable[metric]

        return {
            "type": "comparison",
            "metric": metric,
            "x": period_column,
            "labels": [year for year, _ in values],
            "columns": [column for _, column in values],
        }

    question_lower = question.lower()

    chart_requested = any(
        phrase in question_lower
        for phrase in (
            "chart", "graph", "plot", "visualize",
            "monthly", "by ", "per ", "across ",
        )
    )

    if not chart_requested or len(columns) < 2:
        return None

    categorical_columns = [
        i for i in range(len(columns))
        if i not in numeric_columns
    ]

    if not categorical_columns:
        return None

    x_index = categorical_columns[0]
    y_index = numeric_columns[0]

    x_name = columns[x_index].lower()

    is_time_dimension = any(
        term in x_name
        for term in ("date", "time", "month", "year", "quarter")
    )

    return {
        "type": "line" if is_time_dimension else "bar",
        "x": columns[x_index],
        "y": columns[y_index],
    }
