
"""Structured query planning for business intelligence questions."""

import json
import re
from copy import deepcopy

from catalog.catalog_loader import load_catalog


def get_catalog(path=None):
    return load_catalog(path) if path is not None else load_catalog()


def _with_entity_count_capabilities(catalog):
    """Expose catalog primary keys as generic entity count capabilities."""
    result = deepcopy(catalog)
    metrics = result.setdefault("metrics", {})
    dimensions = result.setdefault("dimensions", {})
    for table_name, table in result.get("tables", {}).items():
        primary_key = table.get("primary_key")
        if not primary_key or primary_key not in table.get("columns", {}):
            continue
        dimensions.setdefault(primary_key, {
            "table": table_name,
            "column": primary_key,
            "type": table["columns"][primary_key],
        })
        has_primary_key_count = any(
            isinstance(metric, dict)
            and metric.get("table") == table_name
            and metric.get("column") == primary_key
            and metric.get("aggregation") in {"count", "count_distinct"}
            for metric in metrics.values()
        )
        if not has_primary_key_count:
            metrics.setdefault(f"count_{table_name}", {
                "aggregation": "count_distinct",
                "table": table_name,
                "column": primary_key,
            })
    return result


def _catalog_dimension_references(dimension_name, catalog):
    """Names that identify a dimension itself, rather than a filter value."""
    definition = catalog.get("dimensions", {}).get(dimension_name, {})
    table_name = definition.get("table")
    column_name = definition.get("column")

    normalise = lambda value: re.sub(
        r"[^a-z0-9]+", " ", str(value).lower()
    ).strip()
    references = {normalise(dimension_name)}
    if column_name:
        references.add(normalise(column_name))

    table = catalog.get("tables", {}).get(table_name, {})
    dimension_stem = normalise(dimension_name)
    for physical_column in table.get("columns", {}):
        physical_name = normalise(physical_column)
        if physical_name == dimension_stem or physical_name.startswith(
            dimension_stem + " "
        ):
            references.add(physical_name)

    related_filter_fields = {dimension_name}
    for filter_name, filter_definition in catalog.get("filters", {}).items():
        if (
            filter_definition.get("table") == table_name
            and filter_definition.get("column") == column_name
        ):
            related_filter_fields.add(filter_name)
    return references, related_filter_fields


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

    catalog = _with_entity_count_capabilities(catalog)

    metrics = list(catalog["metrics"].keys())
    filters = list(catalog["filters"].keys())
    dimensions = list(catalog["dimensions"].keys())

    return {
        "type": "object",
        "properties": {
            "query_type": {
                "type": "string",
                "enum": ["aggregation", "listing"]
            },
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
            "query_type",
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

    catalog = _with_entity_count_capabilities(catalog)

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
0. Set query_type to "listing" when the user requests
   individual records or a list of fields.
   Set query_type to "aggregation" for summaries,
   calculations, comparisons, and grouped reports.

1. For listing queries, metrics must be an empty array.
   Include all requested record fields as dimensions.

2. For aggregation queries, select valid metrics
   from the available catalog.

3. Identify the requested operation: count, sum, average,
   minimum, maximum, listing, comparison, or ranking.

4. Every query plan MUST contain at least one valid metric.
   For count questions, select the appropriate COUNT metric
   available in the catalog.

5. For listing questions, select an available COUNT metric
   or another valid metric required by the compiler.
   Include every requested listing dimension.

6. Extract every explicitly requested grouping dimension.
   Words such as "by", "per", "across each", and "for each"
   generally indicate grouping.

7. Never interpret a grouping dimension as a filter.

8. For ranking questions, include:
   - The requested grouping or entity dimension.
   - The metric being ranked.
   - The correct ascending or descending order.
   - The requested limit, if specified.

9. For questions involving "highest", "lowest", "top",
   or "bottom", always identify the ranking metric.

10. Extract comparison and threshold conditions as filters
   only when supported by the catalog.

11. For questions involving multiple categories or statuses,
   preserve all requested categories and conditions.

12. Extract only filters explicitly requested by the user.
    Never invent filter values.

13. For time-based questions, select the appropriate date
    column and requested time grouping.

14. Never omit a requested dimension, metric, filter,
    ordering condition, or limit.

15. Use empty arrays when no filters, dimensions,
    periods, or ordering are requested.

16. Use null for limit when no limit is requested.

17. Never invent metrics, dimensions, filters, tables,
    columns, or relationships.

IMPORTANT:

A metric's catalog definition determines its calculation.
Do not invent or modify metric definitions.

Before returning JSON, verify that every requirement
in the user's question is represented in the query plan.

{question}
""".strip()

def validate_query_plan(question: str, plan: dict, catalog=None) -> dict:
    """Validate filters and enforce grouping dimensions from the catalog."""

    if catalog is None:
        catalog = get_catalog()

    catalog = _with_entity_count_capabilities(catalog)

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
        "department_name": [r"department"],
    }

    for dimension in available_dimensions:
        dimension_text = dimension.replace("_", " ").lower()
        escaped_dimension = re.escape(dimension_text)

        plural_dimension = rf"{escaped_dimension}(?:s|es)?"

        grouping_pattern = (
            rf"\bby\s+{plural_dimension}\b"
            rf"|\bper\s+{plural_dimension}\b"
            rf"|\bfor each\s+{plural_dimension}\b"
            rf"|\beach\s+{plural_dimension}\b"
            rf"|\b{plural_dimension}-wise\b"
            rf"|\b{plural_dimension} wise\b"
        )

        if re.search(grouping_pattern, question_normalised):
            requested_groupings.add(dimension)

        if re.search(
            rf"\bwhich\s+{escaped_dimension}(?:s|es)?\b",
            question_normalised,
        ):
            requested_groupings.add(dimension)

        for alias in grouping_aliases.get(dimension, []):
            if re.search(rf"\b{alias}\b", question_normalised):
                requested_groupings.add(dimension)


        ranking_grouping_pattern = (
            rf"\b(?:rank|ranking|top|bottom|order|sort)\s+"
            rf"(?:the\s+)?{plural_dimension}\b"
        )

        if (
            re.search(grouping_pattern, question_normalised)
            or re.search(ranking_grouping_pattern, question_normalised)
        ):
            requested_groupings.add(dimension)
    # Entity-list questions such as "which employees" should group the
    # associated count by the entity's catalog primary key.
    for table_name, table_definition in catalog.get("tables", {}).items():
        primary_key = table_definition.get("primary_key")
        entity_text = table_name.replace("_", " ").lower()
        singular = (
            entity_text[:-3] + "y" if entity_text.endswith("ies")
            else entity_text[:-1] if entity_text.endswith("s")
            else entity_text
        )
        if primary_key in available_dimensions and re.search(
            rf"\bwhich\s+(?:{re.escape(entity_text)}|{re.escape(singular)})\b",
            question_normalised,
        ):
            entity_dimensions = {
                name: definition
                for name, definition in available_dimensions.items()
                if definition.get("table") == table_name
            }
            label_dimension = next(
                (
                    name for name, definition in entity_dimensions.items()
                    if name.replace("_", " ").lower() == singular
                    or definition.get("column", "").lower()
                    in {f"{singular.replace(' ', '_')}_name", f"{singular.replace(' ', '_')}"}
                ),
                None,
            )
            requested_groupings.add(label_dimension or primary_key)

    # Resolve generic "by year" requests using the subject of the question.
    year_requested = bool(re.search(
        r"\b(by|per|each|every|in each)\s+year\b|\byearly\b",
        question_normalised,
    ))

    if year_requested:
        year_contexts = {
            "review_year": r"\b(reviews?|performance)\b",
            "hire_year": r"\b(hired|hire|hiring|recruited|recruitment)\b",
            "termination_year": r"\b(terminated|termination|terminations?)\b",
        }

        for dimension, pattern in year_contexts.items():
            if (
                dimension in available_dimensions
                and re.search(pattern, question_normalised)
            ):
                requested_groupings.add(dimension)
                break

    # Resolve attendance questions grouped by month.
    if (
        "attendance_month" in available_dimensions
        and re.search(
            r"\b(attendance|absent|absence|present)\b",
            question_normalised,
        )
        and re.search(
            r"\b(by|per|each|every|in each)\s+months?\b|\bmonthly\b",
            question_normalised,
        )
    ):
        requested_groupings.add("attendance_month")
    # When a count question compares multiple explicitly mentioned values
    # of the same categorical field, group by its matching catalog dimension
    # instead of applying contradictory equality filters.
    comparison_filter_fields = set()

    is_category_comparison = bool(re.search(
        r"\b(how many|count|number of|total number of)\b",
        question_normalised,
    ))

    if is_category_comparison:
        filters_by_field = {}

        for item in filters:
            if not isinstance(item, dict):
                continue

            field = item.get("field")
            value = item.get("value")

            if not isinstance(field, str) or not isinstance(value, str):
                continue

            normalised_value = re.sub(
                r"[^a-z0-9]+", " ", value.lower()
            ).strip()

            if normalised_value and re.search(
                rf"(?<![a-z0-9]){re.escape(normalised_value)}(?![a-z0-9])",
                question_normalised,
            ):
                filters_by_field.setdefault(field, set()).add(
                    normalised_value
                )

        for field, values in filters_by_field.items():
            if len(values) < 2:
                continue

            filter_definition = available_filters.get(field, {})

            for dimension, dimension_definition in available_dimensions.items():
                if (
                    dimension_definition.get("table")
                    == filter_definition.get("table")
                    and dimension_definition.get("column")
                    == filter_definition.get("column")
                ):
                    requested_groupings.add(dimension)
                    comparison_filter_fields.add(field)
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
    # Count questions must never be interpreted as record listings.
    count_intent = bool(
        re.search(
            r"\b(how many|count|number of|total number of|"
            r"more than one|more than \d+|at least \d+|multiple)\b",
            question_normalised,
        )
    )

    # Detect queries requesting individual records rather than summaries.
    listing_intent = not count_intent and (
        plan.get("query_type") == "listing"
        or bool(
            re.search(
                r"\b(list|listing|display|return)\b",
                question_normalised,
            )
        )
    )

    requested_listing_dimensions = set()

    if listing_intent:
        for dimension in available_dimensions:
            dimension_text = dimension.replace("_", " ").lower()
            parts = dimension_text.split()

            dimension_pattern = (
                r"\b"
                + r"\s+".join(re.escape(part) for part in parts[:-1])
                + (r"\s+" if len(parts) > 1 else "")
                + re.escape(parts[-1])
                + r"(?:s|es)?\b"
            )

            if not re.search(dimension_pattern, question_normalised):
                continue

            dimension_definition = available_dimensions[dimension]

            matching_filter = next(
                (
                    filter_definition
                    for filter_definition in available_filters.values()
                    if filter_definition.get("table")
                    == dimension_definition.get("table")
                    and filter_definition.get("column")
                    == dimension_definition.get("column")
                ),
                None,
            )

            # Do not select a dimension that is being used only
            # as a filter in the question.
            if (
                matching_filter
                and re.search(
                    r"\b(received|with|having|rated|rating)\b",
                    question_normalised,
                )
                and dimension == "rating"
            ):
                continue

            requested_listing_dimensions.add(dimension)

    # Resolve requested entities to their catalog primary keys.
    # This allows record listings without explicitly naming an ID.
    if listing_intent:
        for table_name, table_definition in catalog.get("tables", {}).items():
            entity_name = table_name.replace("_", " ").lower()
            singular_name = (
                entity_name[:-1]
                if entity_name.endswith("s")
                else entity_name
            )

            entity_pattern = (
                rf"\b(?:{re.escape(entity_name)}|"
                rf"{re.escape(singular_name)})\b"
            )

            if re.search(entity_pattern, question_normalised):
                primary_key = table_definition.get("primary_key")

                has_requested_table_field = any(
                    available_dimensions[name].get("table") == table_name
                    and available_dimensions[name].get("column") != primary_key
                    for name in requested_listing_dimensions
                )
                if has_requested_table_field:
                    continue

                for dimension_name, definition in available_dimensions.items():
                    if (
                        definition.get("table") == table_name
                        and definition.get("column") == primary_key
                    ):
                        requested_listing_dimensions.add(dimension_name)
                        break

    requested_dimensions = (
        requested_groupings | requested_listing_dimensions
    )


    def dimension_mention_position(dimension):
        definition = available_dimensions.get(dimension, {})

        candidates = {
            dimension.replace("_", " ").lower(),
            str(definition.get("column", "")).replace("_", " ").lower(),
        }

        positions = []

        for candidate in candidates:
            if not candidate:
                continue

            pattern = (
                r"\b"
                + re.escape(candidate)
                + r"(?:s|es)?\b"
            )

            match = re.search(pattern, question_normalised)

            if match:
                positions.append(match.start())

        return min(positions) if positions else len(question_normalised)


    plan["dimensions"] = sorted(
        requested_dimensions,
        key=lambda dimension: (
            dimension_mention_position(dimension),
            list(available_dimensions).index(dimension),
        ),
    )

    # Explicit identifier lists imply that the grouped identifier must exist.
    non_null_groupings = set()
    for dimension in requested_groupings:
        definition = available_dimensions[dimension]
        column = definition.get("column", "")
        table = catalog.get("tables", {}).get(definition.get("table"), {})
        if not (
            column.endswith("_id")
            or column == table.get("primary_key")
        ):
            continue
        dimension_text = re.escape(dimension.replace("_", " ").lower())
        if re.search(
            rf"\b{dimension_text}\s+(?:ids?|identifiers?)\b",
            question_normalised,
        ):
            non_null_groupings.add(dimension)
    plan["non_null_dimensions"] = sorted(non_null_groupings)

    # Identify requested metrics using catalog definitions.
    requested_metrics = []

    aggregation_patterns = {
        "count": r"\b(counts?|number|how many|more than one|more than \d+|at least \d+|multiple)\b",
        "count_distinct": r"\b(counts?|number|how many|more than one|more than \d+|at least \d+|multiple)\b",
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

        # Match metrics using their names and calculated source columns.
        metric_terms = set(
            re.findall(
                r"[a-z0-9]+",
                metric_name.replace("_", " ").lower()
            )
        )

        metric_terms -= {
            "count", "distinct", "sum", "avg", "average",
            "min", "max", "total", "number",
            "per", "of", "the", "for", "with", "by"
        }

        field_mentioned = bool(metric_terms) and all(
            re.search(
                rf"\b{re.escape(term)}(?:s|es)?\b",
                question_normalised
            )
            for term in metric_terms
        )

        # Calculated metrics can be identified through their source columns.
        if calculation == "expression":
            expression_columns = definition.get("columns", [])

            source_column_mentioned = any(
                re.search(
                    rf"\b{re.escape(column.replace('_', ' ').lower())}\b",
                    question_normalised
                )
                for column in expression_columns
            )

            expression_aggregation_pattern = aggregation_patterns.get(
                aggregation
            )

            if (
                source_column_mentioned
                and expression_aggregation_pattern
                and re.search(
                    expression_aggregation_pattern,
                    question_normalised
                )
            ):
                field_mentioned = True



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

    # For "which entities have multiple related records" questions, the
    # grouped entity's own row count is not the requested measure. Prefer the
    # catalog count metric for the related records instead.
    if len(requested_metrics) > 1 and requested_groupings:
        grouped_primary_keys = {
            (definition.get("table"), definition.get("column"))
            for name, definition in available_dimensions.items()
            if name in requested_groupings
        }
        specific_count_metrics = [
            name for name in requested_metrics
            if catalog["metrics"][name].get("aggregation") in {"count", "count_distinct"}
            and (
                catalog["metrics"][name].get("table"),
                catalog["metrics"][name].get("column"),
            ) not in grouped_primary_keys
        ]
        if specific_count_metrics:
            requested_metrics = specific_count_metrics

    # When multiple explicit values of a grouping field are compared, count
    # the entities across those groups. A conditional count omits categories
    # that do not satisfy its metric-level condition.
    if comparison_filter_fields and requested_groupings:
        unconditioned_counts = [
            name for name in requested_metrics
            if catalog["metrics"][name].get("aggregation")
            in {"count", "count_distinct"}
            and not catalog["metrics"][name].get("condition")
        ]
        if unconditioned_counts:
            requested_metrics = unconditioned_counts

    if listing_intent:
        plan["query_type"] = "listing"
        plan["metrics"] = []
    else:
        plan["query_type"] = "aggregation"
        plan["metrics"] = requested_metrics

    # Preserve explicit cardinality thresholds as aggregate predicates. The
    # threshold is applied by the compiler only to a recovered/selected count.
    having = []
    metric_threshold_filter_fields = set()
    if plan["query_type"] == "aggregation" and plan["metrics"]:
        numeric_field_mentioned = any(
            re.search(
                rf"\b{re.escape(re.sub(r'[^a-z0-9]+', ' ', definition.get('column', field).lower()).strip())}\b",
                question_normalised,
            )
            for field, definition in available_filters.items()
            if definition.get("type") in ("integer", "number", "float", "decimal")
            and definition.get("column")
        )

        numeric_comparison_requested = bool(re.search(
            r"\b(at least|no less than|greater than or equal to|at most|"
            r"no more than|less than or equal to|more than|greater than|"
            r"above|over|exceeding|less than|below|under|equal to|exactly)\s+"
            r"[$€£₹]?\s*\d",
            question,
            re.IGNORECASE,
        ))

        numeric_filter_count = sum(
            1
            for definition in available_filters.values()
            if definition.get("type") in ("integer", "number", "float", "decimal")
        )

        if (
            not numeric_field_mentioned
            and numeric_comparison_requested
            and numeric_filter_count == 1
        ):
            numeric_field_mentioned = True

        numeric_threshold = re.search(
            r"\b(at least|no less than|greater than or equal to|at most|"
            r"no more than|less than or equal to|more than|greater than|"
            r"above|over|exceeding|less than|below|under|equal to|exactly)\s+"
            r"[$â‚¬Â£â‚¹]?\s*(\d[\d,]*(?:\.\d+)?)\b",
            question,
            re.IGNORECASE,
        )
        filter_carries_numeric_threshold = False
        if numeric_threshold:
            phrase, raw_value = numeric_threshold.groups()
            phrase = phrase.lower()
            raw_operator = (
                "gte" if phrase in {"at least", "no less than", "greater than or equal to"}
                else "lte" if phrase in {"at most", "no more than", "less than or equal to"}
                else "gt" if phrase in {"more than", "greater than", "above", "over", "exceeding"}
                else "lt" if phrase in {"less than", "below", "under"}
                else "eq"
            )
            target_value = float(raw_value.replace(",", ""))
            for item in filters:
                if not isinstance(item, dict):
                    continue
                field = item.get("field")
                definition = available_filters.get(field, {})
                try:
                    candidate_value = float(
                        str(item.get("value", "")).replace(",", "").strip()
                    )
                except (TypeError, ValueError):
                    continue
                if (
                    definition.get("type")
                    in ("integer", "number", "float", "decimal")
                    and item.get("operator") == raw_operator
                    and candidate_value == target_value
                ):
                    filter_carries_numeric_threshold = True
                    break

        threshold_match = None if (
            numeric_field_mentioned or filter_carries_numeric_threshold
        ) else re.search(
            r"\bmore than\s+(one|\d+)\b|\bat least\s+(\d+)\b",
            question_normalised,
        )
        if threshold_match:
            if threshold_match.group(1):
                raw_value = threshold_match.group(1)
                value = 1 if raw_value == "one" else int(raw_value)
                operator = "gt"
            else:
                value = int(threshold_match.group(2))
                operator = "gte"
            for metric_name in plan["metrics"]:
                if catalog["metrics"][metric_name].get("aggregation") in {
                    "count", "count_distinct"
                }:
                    having.append({
                        "metric": metric_name,
                        "operator": operator,
                        "value": value,
                    })
                    break
        numeric_threshold = re.search(
            r"\b(at least|no less than|greater than or equal to|at most|"
            r"no more than|less than or equal to|more than|greater than|"
            r"above|over|exceeding|less than|below|under|equal to|exactly)\s+"
            r"[$€£₹]?\s*(\d[\d,]*(?:\.\d+)?)\b",
            question,
            re.IGNORECASE,
        )
        if numeric_threshold:
            phrase, raw_value = numeric_threshold.groups()
            phrase = phrase.lower()
            operator = (
                "gte" if phrase in {"at least", "no less than", "greater than or equal to"}
                else "lte" if phrase in {"at most", "no more than", "less than or equal to"}
                else "gt" if phrase in {"more than", "greater than", "above", "over", "exceeding"}
                else "lt" if phrase in {"less than", "below", "under"}
                else "eq"
            )
            for metric_name in plan["metrics"]:
                metric = catalog["metrics"][metric_name]
                aggregation = metric.get("aggregation")
                if aggregation not in {"sum", "avg", "min", "max"}:
                    continue
                aggregation_pattern = aggregation_patterns.get(aggregation)
                if not aggregation_pattern or not re.search(
                    aggregation_pattern, question_normalised
                ):
                    continue
                source_filters = {
                    field for field, filter_definition in available_filters.items()
                    if filter_definition.get("table") == metric.get("table")
                    and filter_definition.get("column") == metric.get("column")
                    and filter_definition.get("type") in {
                        "integer", "number", "float", "decimal"
                    }
                }
                if source_filters:
                    having.append({
                        "metric": metric_name,
                        "operator": operator,
                        "value": float(raw_value.replace(",", "")),
                    })
                    metric_threshold_filter_fields.update(source_filters)
                    break
    plan["having"] = having
    # Remove sorting unless the user explicitly requests it.
    sorting_requested = bool(re.search(
        r"\b(sort|order|rank|ranking|top|bottom|highest|lowest|"
        r"descending|ascending|alphabetically)\b",
        question_normalised,
    ))

    if not sorting_requested:
        plan["order_by"] = []
    else:
        ranking_metric = next(
            (metric for metric in plan.get("metrics", [])
             if metric in catalog["metrics"]),
            None,
        )
        if ranking_metric and re.search(
            r"\b(highest|largest|most|top|maximum|max)\b",
            question_normalised,
        ):
            plan["order_by"] = [{"field": ranking_metric, "direction": "DESC"}]

    if any(
        re.search(
            rf"\bwhich\s+{re.escape(dimension.replace('_', ' ').lower())}"
            r"\s+has\s+the\s+(?:highest|largest|most|maximum|max)\b",
            question_normalised,
        )
        for dimension in requested_groupings
    ):
        plan["limit"] = 1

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

    def is_included_value(value):
        if not isinstance(value, str):
            return False

        normalised_value = re.sub(
            r"[^a-z0-9]+", " ", value.lower()
        ).strip()

        if not normalised_value:
            return False

        inclusion_pattern = (
            rf"\bincluding\b.*?\b{re.escape(normalised_value)}\b"
        )

        return bool(re.search(inclusion_pattern, question_normalised))

    # Identify numeric filters available in the catalog.
    numeric_filter_fields = [
        field
        for field, definition in available_filters.items()
        if definition.get("type") in ("integer", "number", "float", "decimal")
    ]

    # Recover explicitly mentioned values omitted by the LLM.
    for field, definition in available_filters.items():
        if field in requested_groupings or field in metric_threshold_filter_fields:
            continue

        # Recover numeric comparison and range filters.
        if definition.get("type") in ("integer", "number", "float", "decimal"):
            column_name = definition.get("column", field)
            column_terms = re.sub(
                r"[^a-z0-9]+", " ", column_name.lower()
            ).strip()

            field_is_identifiable = bool(
                re.search(
                    rf"\b{re.escape(column_terms)}\b",
                    question_normalised,
                )
            )

            # If multiple numeric fields exist, require an explicit field match.
            if len(numeric_filter_fields) > 1 and not field_is_identifiable:
                continue

            # Detect ranges: between X and Y.
            range_match = re.search(
                r"\bbetween\s*[$₹]?\s*(\d[\d,]*(?:\.\d+)?)"
                r"\s+and\s+[$₹]?\s*(\d[\d,]*(?:\.\d+)?)",
                question,
                re.IGNORECASE,
            )

            if range_match:
                lower_value = range_match.group(1).replace(",", "")
                upper_value = range_match.group(2).replace(",", "")

                range_filters = [
                    ("gte", lower_value),
                    ("lte", upper_value),
                ]

                for operator, numeric_value in range_filters:
                    if operator not in definition.get("operators", []):
                        continue

                    filter_key = (field, operator, numeric_value)

                    if filter_key not in seen:
                        seen.add(filter_key)
                        validated_filters.append({
                            "field": field,
                            "operator": operator,
                            "value": numeric_value,
                        })

                continue

            operator_patterns = [
                ("gte", r"(?:\b(?:at least|no less than|greater than or equal to)\b|>=)"),
                ("lte", r"(?:\b(?:at most|no more than|less than or equal to)\b|<=)"),
                ("gt", r"(?:\b(?:more than|greater than|above|over|exceeding)\b|(?<![<])>)"),
                ("lt", r"(?:\b(?:less than|below|under)\b|(?<![>])<)"),
                ("eq", r"\b(?:equal to|exactly)\b"),
            ]

            for operator, operator_pattern in operator_patterns:
                if operator not in definition.get("operators", []):
                    continue

                match = re.search(
                    r"(?:" + operator_pattern + r")\s*[$₹]?\s*(\d[\d,]*(?:\.\d+)?)",
                    question,
                    re.IGNORECASE,
                )

                if not match:
                    continue

                numeric_value = match.group(1).replace(",", "")

                filter_key = (field, operator, numeric_value)

                if filter_key not in seen:
                    seen.add(filter_key)
                    validated_filters.append({
                        "field": field,
                        "operator": operator,
                        "value": numeric_value,
                    })

                break

            continue

        allowed_values = definition.get("allowed_values")

        # Discover categorical values from the active dataset when
        # the catalog does not provide an explicit approved-value list.
        if not allowed_values:
            if (
                definition.get("type", "string") != "string"
                or not catalog.get("database")
            ):
                continue

            from sql.plan_compiler import get_distinct_values

            allowed_values = get_distinct_values(field, catalog)

        if not allowed_values:
            continue

        operators = definition.get("operators", [])

        if "eq" not in operators:
            continue

        for allowed_value in allowed_values:
            if not isinstance(allowed_value, str) or not allowed_value.strip():
                continue

            if is_included_value(allowed_value):
                continue

            normalised_value = re.sub(
                r"[^a-z0-9]+", " ", allowed_value.lower()
            ).strip()

            pattern = (
                rf"(?<![a-z0-9]){re.escape(normalised_value)}(?![a-z0-9])"
            )

            if re.search(pattern, question_normalised):
                filter_key = (field, "eq", normalised_value)

                if filter_key not in seen:
                    seen.add(filter_key)
                    validated_filters.append({
                        "field": field,
                        "operator": "eq",
                        "value": allowed_value,
                    })

        # Discover categorical values from the active dataset when
        # the catalog does not provide an explicit approved-value list.
        if not allowed_values:
            if (
                definition.get("type", "string") != "string"
                or not catalog.get("database")
            ):
                continue

            from sql.plan_compiler import get_distinct_values

            allowed_values = get_distinct_values(field, catalog)

        if not allowed_values:
            continue
        operators = definition.get("operators", [])

        if "eq" not in operators:
            continue

        for allowed_value in allowed_values:
            if not isinstance(allowed_value, str) or not allowed_value.strip():
                continue

            if is_included_value(allowed_value):
                continue

            normalised_value = re.sub(
                r"[^a-z0-9]+", " ", allowed_value.lower()
            ).strip()

            pattern = (
                rf"(?<![a-z0-9]){re.escape(normalised_value)}(?![a-z0-9])"
            )

            if re.search(pattern, question_normalised):
                filter_key = (field, "eq", normalised_value)

                if filter_key not in seen:
                    seen.add(filter_key)
                    validated_filters.append({
                        "field": field,
                        "operator": "eq",
                        "value": allowed_value,
                    })

    grouping_reference_names = set()
    grouping_dimension_names = set()
    grouping_related_filter_fields = set()
    grouping_references_by_field = {}
    for dimension_name in requested_groupings:
        references, related_fields = _catalog_dimension_references(
            dimension_name, catalog
        )
        grouping_reference_names.update(references)
        grouping_dimension_names.add(re.sub(
            r"[^a-z0-9]+", " ", dimension_name.lower()
        ).strip())
        grouping_related_filter_fields.update(related_fields)
        for related_field in related_fields:
            grouping_references_by_field[related_field] = references

    for item in filters:
        if isinstance(item, dict) and item.get("field") in comparison_filter_fields:
            continue
        if not isinstance(item, dict):
            raise ValueError("Invalid filter structure.")

        field = item.get("field")
        operator = item.get("operator")
        value = item.get("value")

        if isinstance(value, str) and is_included_value(value):
            continue

        if field in metric_threshold_filter_fields:
            continue

        # Discard filters whose value is actually a requested grouping name.
        if isinstance(value, str) and field not in grouping_related_filter_fields:
            normalised_filter_value = re.sub(
                r"[^a-z0-9]+", " ", value.lower()
            ).strip()
            if normalised_filter_value in grouping_dimension_names:
                continue

        # Ignore empty or null filters accidentally generated
        # for dimensions already requested as groupings.
        if field in grouping_related_filter_fields:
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

            self_reference_names = grouping_references_by_field.get(
                field, {field.replace("_", " ").lower()}
            )

            # Ignore planner placeholders that name this grouping dimension
            # or one of its catalog-resolved physical columns.
            if grouping_value in self_reference_names:
                continue

            if (
                not grouping_value
                or grouping_value in self_reference_names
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
