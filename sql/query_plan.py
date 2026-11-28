
"""Structured query planning for business intelligence questions."""

import json
import re

from catalog.catalog_loader import load_catalog


def get_catalog(path=None):
    return load_catalog(path) if path is not None else load_catalog()


def _metric_semantics_are_valid(metric_name, catalog, visited=None):
    """Check whether a metric follows approved semantic definitions."""

    if visited is None:
        visited = set()

    if metric_name in visited:
        return False

    visited.add(metric_name)

    metric = catalog["metrics"].get(metric_name)

    if metric is None:
        return False

    if metric.get("calculation") == "ratio":
        numerator_valid = _metric_semantics_are_valid(
            metric["numerator"], catalog, visited.copy()
        )
        denominator_valid = _metric_semantics_are_valid(
            metric["denominator"], catalog, visited.copy()
        )
        return numerator_valid and denominator_valid

    aggregation = metric.get("aggregation")

    if aggregation not in ("sum", "avg", "min", "max"):
        return True

    table_name = metric.get("table")
    column_name = metric.get("column")

    table = catalog.get("tables", {}).get(table_name, {})
    profiles = table.get("semantic_profiles", {})
    profile = profiles.get(column_name, {})

    approvals = profile.get("field_approval", {})

    if approvals.get("role") == "approved":
        if profile.get("role") != "measure":
            return False

    if (
        aggregation == "sum"
        and approvals.get("percentage_scale") == "approved"
        and profile.get("percentage_scale") is not None
    ):
        return False

    return True


def build_query_plan_schema(catalog=None):
    """Build the LLM JSON schema from the dataset catalog."""

    if catalog is None:
        catalog = get_catalog()

    metrics = list(catalog["metrics"].keys())
    filters = list(catalog["filters"].keys())
    dimensions = list(catalog["dimensions"].keys())

    return {
        "type": "object",
        "properties": {
            "metrics": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": metrics
                }
            },
            "filters": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "field": {
                            "type": "string",
                            "enum": filters
                        },
                        "operator": {
                            "type": "string",
                            "enum": sorted({
                                operator
                                for definition in catalog["filters"].values()
                                for operator in definition["operators"]
                            })
                        },
                        "value": {"type": "string"}
                    },
                    "required": ["field", "operator", "value"],
                    "additionalProperties": False
                }
            },
            "dimensions": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": dimensions
                }
            },
            "periods": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "label": {"type": "string"},
                        "start_date": {"type": "string"},
                        "end_date": {"type": "string"},
                        "date_column": {"type": "string"}
                    },
                    "required": [
                        "label",
                        "start_date",
                        "end_date"
                    ],
                    "additionalProperties": False
                }
            },
            "order_by": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "field": {
                            "type": "string",
                            "enum": metrics + dimensions
                        },
                        "direction": {
                            "type": "string",
                            "enum": ["ASC", "DESC"]
                        }
                    },
                    "required": ["field", "direction"],
                    "additionalProperties": False
                }
            },
            "limit": {
                "type": ["integer", "null"]
            }
        },
        "required": [
            "metrics",
            "filters",
            "dimensions",
            "periods",
            "order_by",
            "limit"
        ],
        "additionalProperties": False
    }
QUERY_PLAN_SCHEMA = build_query_plan_schema()

def build_query_plan_prompt(question: str, catalog=None) -> str:
    """Build a dataset-independent query planning prompt."""

    if catalog is None:
        catalog = get_catalog()

    return f"""
You are an expert business intelligence query planner.

Extract the requirements from the user's question.
Return only a valid JSON query plan.

DATASET:
{catalog.get("dataset_name", catalog.get("dataset_id"))}

DATABASE TABLES AND COLUMNS:
{json.dumps(catalog["tables"], indent=2)}

RELATIONSHIPS:
{json.dumps(catalog["joins"], indent=2)}

AVAILABLE METRICS AND DEFINITIONS:
{json.dumps(catalog["metrics"], indent=2)}

AVAILABLE DATE COLUMNS:
{json.dumps(catalog.get("date_columns", {}), indent=2)}

AVAILABLE DIMENSIONS:
{json.dumps(catalog["dimensions"], indent=2)}

AVAILABLE FILTERS:
{json.dumps(catalog["filters"], indent=2)}

EXTRACTION RULES:

1. Select metrics only from the catalog.
2. Select dimensions only from the catalog.
3. Select filters only from the catalog.
4. Never invent a filter value.
5. A requested grouping dimension is not a filter.
6. Extract only filters explicitly mentioned by the user.
7. Never use empty, null, or unknown filter values.
8. Do not add a filter when the metric definition
   already handles that condition.
9. Extract requested time periods using exclusive end dates.
10. When a date column is relevant, select it from AVAILABLE DATE COLUMNS.
11. Use date-column keywords to identify the relevant date field.
12. Use empty arrays when no filters, dimensions,
    periods, or ordering are requested.
13. Use null for limit when no ranking limit is requested.
14. Never return metrics outside the catalog.
15. Never return tables, columns, or relationships
    outside the catalog.

IMPORTANT:
A metric's catalog definition determines its calculation.
Do not invent or modify metric definitions.

Return the query plan for this question:

{question}
""".strip()

def validate_query_plan(question: str, plan: dict, catalog=None) -> dict:
    """Validate filters and enforce grouping dimensions from the catalog."""

    if catalog is None:
        catalog = get_catalog()

    available_dimensions = catalog["dimensions"]
    available_filters = catalog["filters"]

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Original question is required.")

    if not isinstance(plan, dict):
        raise ValueError("Query plan must be a dictionary.")

    filters = plan.get("filters")

    if not isinstance(filters, list):
        raise ValueError("Query plan filters must be a list.")

    if not isinstance(plan.get("dimensions"), list):
        raise ValueError("Query plan dimensions must be a list.")

    question_normalised = re.sub(
        r"[^a-z0-9]+", " ", question.lower()
    ).strip()

    # Detect grouping requests from all catalog dimensions.
    requested_groupings = set()

    grouping_aliases = {
        "segment": [r"customer\s+segment"],
        "quarter": [r"quarterly"],
    }

    for dimension in available_dimensions:
        dimension_text = dimension.replace("_", " ").lower()
        escaped_dimension = re.escape(dimension_text)

        grouping_pattern = (
            rf"\bby\s+{escaped_dimension}\b"
            rf"|\bper\s+{escaped_dimension}\b"
            rf"|\bfor each\s+{escaped_dimension}\b"
            rf"|\beach\s+{escaped_dimension}\b"
            rf"|\b{escaped_dimension}-wise\b"
            rf"|\b{escaped_dimension} wise\b"
        )

        if re.search(grouping_pattern, question_normalised):
            requested_groupings.add(dimension)

        for alias in grouping_aliases.get(dimension, []):
            if re.search(rf"\b{alias}\b", question_normalised):
                requested_groupings.add(dimension)


        if re.search(grouping_pattern, question_normalised):
            requested_groupings.add(dimension)
    # Resolve generic "by year" requests using the subject of the question.
    year_requested = bool(re.search(
        r"\b(by|per|each)\s+year\b|\byearly\b",
        question_normalised,
    ))

    if year_requested:
        year_contexts = {
            "review_year": r"\b(reviews?|performance)\b",
            "hire_year": r"\b(hired|hire|hiring)\b",
            "termination_year": r"\b(terminated|terminations?)\b",
        }

        for dimension, pattern in year_contexts.items():
            if (
                dimension in available_dimensions
                and re.search(pattern, question_normalised)
            ):
                requested_groupings.add(dimension)
                break
    for dimension in requested_groupings:
        if dimension not in plan["dimensions"]:
            plan["dimensions"].append(dimension)

    placeholder_filter_values = {
        "unknown",
        "none",
        "null",
        "n a",
        "na",
        "not specified",
    }
    # Keep only dimensions explicitly requested by the user.
    plan["dimensions"] = [
        dimension
        for dimension in plan["dimensions"]
        if dimension in requested_groupings
    ]

    # Identify requested metrics using catalog definitions.
    requested_metrics = []

    aggregation_patterns = {
        "count": r"\b(counts?|number|how many)\b",
        "count_distinct": r"\b(counts?|number|how many)\b",
        "sum": r"\b(totals?|total|sum|combined)\b",
        "avg": r"\b(average|avg|mean)\b",
        "min": r"\b(minimum|lowest|smallest)\b",
        "max": r"\b(maximum|highest|largest)\b",
    }

    for metric_name, definition in catalog["metrics"].items():

        if not _metric_semantics_are_valid(metric_name, catalog):
            continue

        aggregation = definition.get("aggregation")
        calculation = definition.get("calculation")

        # Match metrics using their names, not shared database columns.
        metric_terms = set(
            re.findall(
                r"[a-z0-9]+",
                metric_name.replace("_", " ").lower()
            )
        )

        metric_terms -= {
            "count", "distinct", "sum", "avg", "average",
            "min", "max", "total", "number"
        }

        field_mentioned = any(
            re.search(
                rf"\b{re.escape(term)}(?:s|es)?\b",
                question_normalised
            )
            for term in metric_terms
        )

        # Handle terminology that differs from metric names.
        if metric_name == "termination_count":
            field_mentioned = bool(re.search(
                r"\b(terminated|terminations?)\b",
                question_normalised
            ))
                # Termination questions should not also select employee_count.
        if (
            metric_name == "employee_count"
            and re.search(
                r"\b(terminated|terminations?)\b",
                question_normalised
            )
        ):
            field_mentioned = False

        aggregation_pattern = aggregation_patterns.get(aggregation)

        aggregation_requested = (
            bool(aggregation_pattern)
            and bool(re.search(aggregation_pattern, question_normalised))
        )

        if calculation == "ratio":
            aggregation_requested = field_mentioned

        # "Show employees hired by year" implies an employee count.
        if (
            metric_name == "employee_count"
            and re.search(
                r"\b(hired|hire|hiring|recruited|recruitment)\b",
                question_normalised
            )
        ):
            aggregation_requested = True

        # "Show terminations by year" implies a termination count.
        if (
            metric_name == "termination_count"
            and re.search(
                r"\b(terminated|terminations?)\b",
                question_normalised
            )
        ):
            aggregation_requested = True

        if field_mentioned and aggregation_requested:
            requested_metrics.append(metric_name)

    plan["metrics"] = requested_metrics
    # Remove sorting unless the user explicitly requests it.
    sorting_requested = bool(re.search(
        r"\b(sort|order|rank|ranking|top|bottom|highest|lowest|"
        r"descending|ascending|alphabetically)\b",
        question_normalised,
    ))

    if not sorting_requested:
        plan["order_by"] = []

    # Keep date periods only when the question specifies
    # an actual time constraint, not merely a time grouping.
    date_intent = bool(re.search(
        r"\b(?:19|20)\d{2}\b"
        r"|\b(?:january|february|march|april|may|june|july|"
        r"august|september|october|november|december)\b"
        r"|\b(?:last|previous|current|this|next)\s+\d*\s*"
        r"(?:days?|weeks?|months?|quarters?|years?)\b"
        r"|\b(?:this|last|previous|next)\s+year\b",
        question_normalised,
    ))

    if not date_intent:
        plan["periods"] = []
    else:
        date_columns = catalog.get("date_columns", {})
        selected_date_column = None

        for date_name, definition in date_columns.items():
            keywords = definition.get("keywords", [])

            if any(
                re.search(
                    rf"\b{re.escape(keyword.lower())}\b",
                    question_normalised
                )
                for keyword in keywords
            ):
                selected_date_column = definition["column"]
                break

        if selected_date_column:
            for period in plan["periods"]:
                period["date_column"] = selected_date_column


    validated_filters = []
    seen = set()

    for item in filters:
        if not isinstance(item, dict):
            raise ValueError("Invalid filter structure.")

        field = item.get("field")
        operator = item.get("operator")
        value = item.get("value")

        # Ignore empty or null filters accidentally generated
        # for dimensions already requested as groupings.
        if field in requested_groupings:
            if (
                value is None
                or not isinstance(value, str)
                or not value.strip()
                or value.strip().lower() == "null"
            ):
                continue

            grouping_value = re.sub(
                r"[^a-z0-9]+", " ", value.lower()
            ).strip()

            grouping_field = field.replace("_", " ").lower()

            if (
                not grouping_value
                or grouping_value == grouping_field
                or not re.search(
                    rf"(?<![a-z0-9]){re.escape(grouping_value)}(?![a-z0-9])",
                    question_normalised,
                )
            ):
                if grouping_value in placeholder_filter_values:
                    continue

                raise ValueError(
                    f"Invented filter detected: {field} = {value}"
                )

        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"Empty filter value detected for {field}."
            )

        value_normalised = re.sub(
            r"[^a-z0-9]+", " ", value.lower()
        ).strip()

        if not value_normalised:
            raise ValueError("Invalid filter value.")

        pattern = (
            rf"(?<![a-z0-9]){re.escape(value_normalised)}(?![a-z0-9])"
        )

        if not re.search(pattern, question_normalised):


            # Ignore filters whose values were not explicitly
            # mentioned in the user's question.
            if catalog.get("dataset_id") == "hr_analytics":
                continue

            raise ValueError(
                f"Invented filter detected: {field} = {value}"
            )

        filter_key = (field, operator, value_normalised)

        if filter_key not in seen:
            seen.add(filter_key)
            validated_filters.append(item)

    plan["filters"] = validated_filters

    return plan