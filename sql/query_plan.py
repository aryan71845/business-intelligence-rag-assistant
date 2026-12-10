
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

    # Derive distinct counts for entities represented by foreign-key
    # values in related tables.
    for join in result.get("joins", []):
        left_table = join.get("left_table")
        right_table = join.get("right_table")
        left_column = join.get("left_column")
        right_column = join.get("right_column")

        left_definition = result.get("tables", {}).get(left_table, {})
        right_definition = result.get("tables", {}).get(right_table, {})

        left_primary_key = left_definition.get("primary_key")
        right_primary_key = right_definition.get("primary_key")

        related_entity = None

        if (
            left_column == left_primary_key
            and right_column in right_definition.get("columns", {})
            and right_column != right_primary_key
        ):
            related_entity = (
                left_table,
                right_table,
                right_column,
            )

        elif (
            right_column == right_primary_key
            and left_column in left_definition.get("columns", {})
            and left_column != left_primary_key
        ):
            related_entity = (
                right_table,
                left_table,
                left_column,
            )

        if related_entity is None:
            continue

        entity_table, related_table, foreign_key = related_entity

        metric_name = (
            f"count_{entity_table}_in_{related_table}"
        )

        metrics.setdefault(metric_name, {
            "aggregation": "count_distinct",
            "table": related_table,
            "column": foreign_key,
            "entity_count_scope": "related",
            "entity_table": entity_table,
            "related_table": related_table,
        })
    return result


def _normalise_filter_token(value):
    return re.sub(r"[^a-z0-9]+", " ", str(value).lower()).strip()


def _is_obvious_planner_filter_hallucination(value, question_normalised, catalog):
    """Return True only for clear model placeholders, not user-specified values."""
    normalised_value = _normalise_filter_token(value)
    if not normalised_value:
        return True

    value_pattern = (
        rf"(?<![a-z0-9]){re.escape(normalised_value)}(?![a-z0-9])"
    )
    if not re.search(value_pattern, question_normalised):
        return True

    planner_terms = {
        "all", "total", "average", "maximum", "minimum", "max", "min",
        "highest", "lowest", "best", "worst", "top", "bottom", "null",
        "none", "unknown",
    }
    if normalised_value in planner_terms or re.match(
        r"^(highest|lowest|best|worst|top|bottom|most|least)\b",
        normalised_value,
    ):
        return True

    catalog_names = set()
    for section in ("metrics", "dimensions", "filters"):
        for name, definition in catalog.get(section, {}).items():
            catalog_names.add(_normalise_filter_token(name))
            if isinstance(definition, dict):
                for key in ("column", "table"):
                    if definition.get(key):
                        catalog_names.add(
                            _normalise_filter_token(definition[key])
                        )

    return normalised_value in catalog_names



def sanitize_query_plan_filters(question: str, plan: dict, catalog=None) -> dict:
    """Remove unrequested filters and safely detect misassigned categorical values."""
    if catalog is None:
        catalog = get_catalog()

    if not isinstance(plan, dict) or not isinstance(plan.get("filters"), list):
        return plan

    result = deepcopy(plan)
    question_normalised = _normalise_filter_token(question)
    available_filters = catalog.get("filters", {})
    allowed_values_cache = {}

    def get_allowed_values(field, definition):
        if field in allowed_values_cache:
            return allowed_values_cache[field]

        allowed_values = definition.get("allowed_values")

        if not allowed_values and catalog.get("database"):
            from sql.plan_compiler import get_distinct_values
            allowed_values = get_distinct_values(field, catalog)

        normalised_values = {
            _normalise_filter_token(value)
            for value in (allowed_values or [])
            if value is not None
        }

        allowed_values_cache[field] = normalised_values
        return normalised_values

    # Collect years already represented by date periods.
    period_years = set()

    for period in result.get("periods", []):
        if not isinstance(period, dict):
            continue

        for key in ("label", "start_date", "end_date"):
            value = period.get(key)

            if isinstance(value, str):
                period_years.update(
                    re.findall(r"\b(?:19|20)\d{2}\b", value)
                )

    sanitised_filters = []

    for item in result["filters"]:
        if not isinstance(item, dict):
            sanitised_filters.append(item)
            continue

        field = item.get("field")
        value = item.get("value")
        definition = available_filters.get(field, {})
        if (
            definition.get("type", "string") != "string"
            and isinstance(value, str)
        ):
            malformed_numeric = re.fullmatch(
                r"\s*(?:>=|<=|!=|<>|>|<|=)\s*(-?\d+(?:\.\d+)?)\s*",
                value,
            )

            if malformed_numeric:
                numeric_value = malformed_numeric.group(1)
                numeric_pattern = (
                    rf"(?<![a-z0-9]){re.escape(numeric_value)}"
                    rf"(?![a-z0-9])"
                )

                if not re.search(numeric_pattern, question_normalised):
                    continue

                item["value"] = numeric_value
                value = numeric_value
        if (
            definition.get("type", "string") != "string"
            or not isinstance(value, str)
            or value.strip().lower() == "null"
        ):
            if (
                definition.get("type", "string") == "string"
                and isinstance(value, str)
                and _is_obvious_planner_filter_hallucination(
                    value, question_normalised, catalog
                )
            ):
                continue

            sanitised_filters.append(item)
            continue

        normalised_value = _normalise_filter_token(value)

        if _is_obvious_planner_filter_hallucination(
            value, question_normalised, catalog
        ):
            continue

        value_pattern = (
            rf"(?<![a-z0-9]){re.escape(normalised_value)}(?![a-z0-9])"
        )

        # Remove values not explicitly mentioned by the user.
        if not re.search(value_pattern, question_normalised):
            continue

        current_allowed_values = get_allowed_values(field, definition)

        if not current_allowed_values:
            sanitised_filters.append(item)
            continue

        if normalised_value in current_allowed_values:
            sanitised_filters.append(item)
            continue

        # A year already represented by a date period is not a category.
        if (
            re.fullmatch(r"(?:19|20)\d{2}", normalised_value)
            and normalised_value in period_years
        ):
            continue

        # Check whether the value belongs uniquely to another field.
        matching_other_fields = []

        for other_field, other_definition in available_filters.items():
            if other_field == field:
                continue

            if other_definition.get("type", "string") != "string":
                continue

            other_allowed_values = get_allowed_values(
                other_field, other_definition
            )

            if normalised_value in other_allowed_values:
                matching_other_fields.append(other_field)

        if len(matching_other_fields) == 1:
            # The validator's recovery stage will reconstruct the right filter.
            continue

        # Keep unresolved values so strict validation can reject them.
        sanitised_filters.append(item)

    result["filters"] = sanitised_filters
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
    approval_status = metric.get("approval_status")
    if approval_status is not None and approval_status != "approved":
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
                                for operator in (
                                    list(definition["operators"])
                                    + (["in"] if definition.get("type", "string") == "string" else [])
                                )
                            })
                        },
                        "value": {
                            "anyOf": [
                                {"type": "string"},
                                {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "minItems": 1,
                                    "uniqueItems": True,
                                },
                            ]
                        }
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
            "distinct_dimensions": {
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

4. Every aggregation query MUST contain at least one valid
   metric or one distinct_dimensions entry.

   When the user explicitly asks for the number of different,
   distinct, or unique values of a dimension, select that
   catalog dimension in distinct_dimensions.

   Do not add that dimension to the grouping dimensions
   unless the user separately requests a grouped result.

   For ordinary record-count questions, select the appropriate
   COUNT metric available in the catalog.

5. Listing queries MUST NOT contain aggregation metrics.
   Include every requested listing dimension.

6. Extract every explicitly requested grouping dimension.
   Words such as "by", "per", "across each", and "for each"
   generally indicate grouping.

7. Distinguish filters from grouping dimensions:
   - "for Mumbai", "in Mumbai", and "where city is Mumbai"
     mean a filter: city = Mumbai.
   - "by city", "per city", and "across cities"
     mean grouping by city.
   - A specific category, city, region, or status value
     must be a filter unless the user explicitly requests
     a breakdown or comparison across those values.
   - Never turn a specific requested value into a grouping.

8. Never interpret a grouping dimension as a filter.

9. For ranking questions, include:
   - The requested grouping or entity dimension.
   - The metric being ranked.
   - The correct ascending or descending order.
   - The requested limit, if specified.

10. For questions involving "highest", "lowest", "top",
   or "bottom", always identify the ranking metric.

11. Extract comparison and threshold conditions as filters
   only when supported by the catalog.

12. For questions involving multiple categories or statuses,
   preserve all requested categories and conditions.

13. Extract only filters explicitly requested by the user.
    Never invent filter values.

14. For time-based questions, select the appropriate date
    column and requested time grouping.

15. Never omit a requested dimension, metric, filter,
    ordering condition, or limit.

16. Use empty arrays when no filters, dimensions,
    periods, or ordering are requested.

17. Use null for limit when no limit is requested.

18. Never invent metrics, dimensions, filters, tables,
    columns, or relationships.

IMPORTANT:

A metric's catalog definition determines its calculation.
Do not invent or modify metric definitions.

Before returning JSON, verify that every requirement
in the user's question is represented in the query plan.

{question}
""".strip()

def validate_query_plan(
    question: str,
    plan: dict,
    catalog=None,
    selected_date_role=None,
) -> dict:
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

    # Grouping aliases are supplied by the active dataset catalog.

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
            rf"|\bacross\s+{plural_dimension}"
            rf"(?:\s+(?:levels?|categories|types|groups))?\b"
        )

        # Also recognise qualified references such as
        # "for each departments.department_name".
        dimension_definition = available_dimensions[dimension]
        dimension_table = dimension_definition.get("table", "")
        dimension_column = dimension_definition.get("column", "")

        if dimension_table and dimension_column:
            table_text = dimension_table.replace("_", " ").lower()
            column_text = dimension_column.replace("_", " ").lower()

            # Preserve the original table name and support its
            # singular form in natural-language references.
            table_variants = {table_text}

            if table_text.endswith("ies"):
                table_variants.add(table_text[:-3] + "y")
            elif table_text.endswith("s") and not table_text.endswith("ss"):
                table_variants.add(table_text[:-1])

            qualified_table = (
                "(?:"
                + "|".join(
                    re.escape(value)
                    for value in sorted(
                        table_variants,
                        key=len,
                        reverse=True,
                    )
                )
                + ")"
            )

            qualified_dimension = (
                rf"{qualified_table}\s+"
                rf"{re.escape(column_text)}"
            )

            qualified_grouping_pattern = (
                rf"\bby\s+{qualified_dimension}\b"
                rf"|\bper\s+{qualified_dimension}\b"
                rf"|\bfor each\s+{qualified_dimension}\b"
                rf"|\beach\s+{qualified_dimension}\b"
                rf"|\bacross\s+{qualified_dimension}\b"
            )

            grouping_pattern = (
                rf"(?:{grouping_pattern}|{qualified_grouping_pattern})"
            )

        if re.search(grouping_pattern, question_normalised):
            requested_groupings.add(dimension)

        if re.search(
            rf"\bwhich\s+{escaped_dimension}(?:s|es)?\b",
            question_normalised,
        ):
            requested_groupings.add(dimension)

        for alias in available_dimensions[dimension].get("aliases", []):
            alias_text = re.sub(
                r"[^a-z0-9]+", " ", alias.lower()
            ).strip()

            if alias_text and re.search(
                rf"\b{re.escape(alias_text)}\b",
                question_normalised,
            ):
                requested_groupings.add(dimension)


        ranking_grouping_pattern = (
            rf"\b(?:rank|ranking|top|bottom|order|sort)\s+"
            rf"(?:the\s+)?{plural_dimension}\b"
        )

        frequency_grouping_pattern = (
            rf"\b(?:most\s+)?(?:common|frequent)\s+"
            rf"{plural_dimension}\b"
        )

        if (
            re.search(grouping_pattern, question_normalised)
            or re.search(ranking_grouping_pattern, question_normalised)
            or re.search(frequency_grouping_pattern, question_normalised)
        ):
            requested_groupings.add(dimension)
    # Grouping by an entity, such as "for each branch" or
    # "by each customer", should use its catalog label dimension
    # or primary key when no label dimension is configured.
    for table_name, table_definition in catalog.get("tables", {}).items():
        entity_text = table_name.replace("_", " ").lower()

        if entity_text.endswith("ies"):
            entity_text = entity_text[:-3] + "y"
        elif entity_text.endswith(("ches", "shes", "xes", "zes")):
            entity_text = entity_text[:-2]
        elif entity_text.endswith("s") and not entity_text.endswith("ss"):
            entity_text = entity_text[:-1]

        entity_pattern = (
            rf"\b(?:for\s+each|each|every|per)\s+"
            rf"{re.escape(entity_text)}\b"
        )

        if not re.search(entity_pattern, question_normalised):
            continue

        primary_key = table_definition.get("primary_key")
        label_dimension = table_definition.get("label_dimension")

        selected_dimension = (
            label_dimension
            if label_dimension in available_dimensions
            else next(
                (
                    name
                    for name, definition in available_dimensions.items()
                    if definition.get("table") == table_name
                    and definition.get("column") == primary_key
                ),
                None,
            )
        )

        if selected_dimension:
            requested_groupings.add(selected_dimension)
    # Entity-list questions such as "which employees" should group the
    # associated count by the entity's catalog primary key.
    for table_name, table_definition in catalog.get("tables", {}).items():
        primary_key = table_definition.get("primary_key")
        entity_text = table_name.replace("_", " ").lower()

        entity_names = {
            entity_text,
            (
                entity_text[:-3] + "y" if entity_text.endswith("ies")
                else entity_text[:-1] if entity_text.endswith("s")
                else entity_text
            ),
        }

        entity_names.update(
            alias.replace("_", " ").strip().lower()
            for alias in table_definition.get("entity_aliases", [])
            if isinstance(alias, str) and alias.strip()
        )

        entity_pattern = (
            r"\bwhich\s+(?:"
            + "|".join(
                re.escape(name)
                for name in sorted(entity_names, key=len, reverse=True)
                if name
            )
            + r")\b"
        )

        if primary_key in available_dimensions and re.search(
            entity_pattern,
            question_normalised,
        ):
            entity_dimensions = {
                name: definition
                for name, definition in available_dimensions.items()
                if definition.get("table") == table_name
            }
            label_dimension = table_definition.get("label_dimension")

            if label_dimension not in entity_dimensions:
                label_dimension = None
            requested_groupings.add(label_dimension or primary_key)


    # Resolve date groupings using catalog date roles and dimension metadata.
    requested_period = None

    period_patterns = {
        "year": r"\b(?:by|per|each|every|in each)\s+years?\b|\byearly\b",
        "month": r"\b(?:by|per|each|every|in each)\s+months?\b|\bmonthly\b",
        "quarter": r"\b(?:by|per|each|every|in each)\s+quarters?\b|\bquarterly\b",
    }

    for period, pattern in period_patterns.items():
        if re.search(pattern, question_normalised):
            requested_period = period
            break

    selected_role = None

    if selected_date_role is not None:
        if not isinstance(selected_date_role, dict):
            raise ValueError("Selected date role must be a dictionary.")

        selected_table = selected_date_role.get("table")
        selected_column = selected_date_role.get("column")

        if not isinstance(selected_table, str) or not isinstance(
            selected_column, str
        ):
            raise ValueError("Selected date role requires a table and column.")

        table_definition = catalog.get("tables", {}).get(selected_table)

        if not table_definition:
            raise ValueError("Selected date table is not in the active catalog.")

        column_type = table_definition.get("columns", {}).get(selected_column)

        if str(column_type).lower() not in {
            "date", "datetime", "timestamp"
        }:
            raise ValueError("Selected column is not a date field.")

        selected_role = {
            "table": selected_table,
            "column": selected_column,
        }

        # "Trends over time" without an explicit grain defaults to monthly.
        temporal_intent = re.search(
            r"\b(?:trend|trends|over time|time series)\b",
            question_normalised,
        )

        if requested_period is None and temporal_intent:
            requested_period = "month"

    if requested_period:
        if selected_role:
            matching_date_roles = [selected_role]
        else:
            date_columns = catalog.get("date_columns", {})
            matching_date_roles = []

            period_match = re.search(
                period_patterns[requested_period],
                question_normalised,
            )

            role_matches = []

            for date_definition in date_columns.values():
                keywords = date_definition.get("keywords", [])

                for keyword in keywords:
                    keyword_matches = list(
                        re.finditer(
                            rf"\b{re.escape(keyword.lower())}\b",
                            question_normalised,
                        )
                    )

                    for keyword_match in keyword_matches:
                        distance = max(
                            0,
                            period_match.start() - keyword_match.end(),
                            keyword_match.start() - period_match.end(),
                        )

                        role_matches.append(
                            (distance, date_definition)
                        )

            if role_matches:
                nearest_distance = min(
                    distance for distance, _ in role_matches
                )

                matching_date_roles = [
                    definition
                    for distance, definition in role_matches
                    if distance == nearest_distance
                ]

            # Resolve date dimensions from table and column names
            # when the catalog has no explicit date-role metadata.
            if not matching_date_roles:
                date_transforms = {"year", "year_month", "quarter"}

                for definition in available_dimensions.values():
                    if definition.get("transform") not in date_transforms:
                        continue

                    table_name = definition.get("table", "")
                    column_name = definition.get("column", "")

                    searchable_names = [
                        table_name.replace("_", " ").lower(),
                        column_name.replace("_", " ").lower(),
                    ]

                    if any(
                        name and re.search(
                            rf"\b{re.escape(name)}\b",
                            question_normalised,
                        )
                        for name in searchable_names
                    ):
                        matching_date_roles.append({
                            "table": table_name,
                            "column": column_name,
                        })

        requested_transforms = {
            "year": {"year"},
            "month": {"month", "year_month"},
            "quarter": {"quarter"},
        }[requested_period]

        for dimension, definition in available_dimensions.items():
            if definition.get("transform") not in requested_transforms:
                continue

            if any(
                definition.get("column") == date_role.get("column")
                and (
                    not date_role.get("table")
                    or definition.get("table") == date_role.get("table")
                )
                for date_role in matching_date_roles
            ):
                requested_groupings.add(dimension)
    # Resolve requests to group records by individual calendar dates.
    raw_date_grouping_intent = bool(re.search(
        r"\b(?:each|every|per)\s+dates?\b"
        r"|\bdate[- ]wise\b"
        r"|\bdaily\b",
        question_normalised,
    ))

    if raw_date_grouping_intent:
        date_columns = catalog.get("date_columns", {})

        if selected_role:
            raw_date_roles = [selected_role]
        else:
            raw_date_roles = [
                definition
                for definition in date_columns.values()
                if any(
                    re.search(
                        rf"\b{re.escape(keyword.lower())}\b",
                        question_normalised,
                    )
                    for keyword in definition.get("keywords", [])
                )
            ]

        # Resolve only an unambiguous date role.
        if len(raw_date_roles) == 1:
            date_role = raw_date_roles[0]

            for dimension, definition in available_dimensions.items():
                if (
                    definition.get("table") == date_role.get("table")
                    and definition.get("column") == date_role.get("column")
                    and definition.get("transform") is None
                ):
                    requested_groupings.add(dimension)
                    break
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

    # Frequency-ranking questions request grouped counts,
    # not individual record listings.
    frequency_ranking_intent = bool(re.search(
        r"\b(?:most\s+(?:common|frequent)|"
        r"(?:most\s+)?(?:common|frequent)\s+"
        r"(?:values?|categories|items|entities))\b",
        question_normalised,
    ))

    # Detect queries requesting individual records rather than summaries.
    listing_intent = (
        not count_intent
        and not frequency_ranking_intent
        and (
        plan.get("query_type") == "listing"
        or bool(
            re.search(
                r"\b(list|listing|display|return)\b",
                question_normalised,
            )
        )
    )
    )
    # Detect explicit requests to count distinct values of a dimension.
    requested_distinct_dimensions = set()

    distinct_intent = bool(re.search(
        r"\b(?:different|distinct|unique)\b",
        question_normalised,
    ))

    if count_intent and distinct_intent:
        for dimension, definition in available_dimensions.items():
            candidates = {
                dimension.replace("_", " ").lower(),
                str(definition.get("column", "")).replace("_", " ").lower(),
            }

            candidates.update(
                re.sub(r"[^a-z0-9]+", " ", alias.lower()).strip()
                for alias in definition.get("aliases", [])
                if isinstance(alias, str)
            )

            for candidate in candidates:
                if not candidate:
                    continue

                variants = {candidate}

                if candidate.endswith("y"):
                    variants.add(candidate[:-1] + "ies")
                elif candidate.endswith(("s", "x", "z", "ch", "sh")):
                    variants.add(candidate + "es")
                else:
                    variants.add(candidate + "s")

                for variant in variants:
                    pattern = (
                        rf"\b(?:different|distinct|unique)\s+"
                        rf"{re.escape(variant)}\b"
                    )

                    if re.search(pattern, question_normalised):
                        requested_distinct_dimensions.add(dimension)
                        break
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

            # Do not return a dimension when its explicitly mentioned
            # value is being used as a filter rather than an output field.
            matching_filter_name = next(
                (
                    filter_name
                    for filter_name, filter_definition
                    in available_filters.items()
                    if filter_definition.get("table")
                    == dimension_definition.get("table")
                    and filter_definition.get("column")
                    == dimension_definition.get("column")
                ),
                None,
            )

            if matching_filter_name:
                filter_value_is_explicit = any(
                    isinstance(item, dict)
                    and item.get("field") == matching_filter_name
                    and isinstance(item.get("value"), str)
                    and bool(
                        re.search(
                            rf"(?<![a-z0-9])"
                            rf"{re.escape(re.sub(r'[^a-z0-9]+', ' ', item['value'].lower()).strip())}"
                            rf"(?![a-z0-9])",
                            question_normalised,
                        )
                    )
                    for item in filters
                )

                if filter_value_is_explicit:
                    continue

            requested_listing_dimensions.add(dimension)

    # Resolve requested entities to their catalog primary keys.
    # This allows record listings without explicitly naming an ID.
    if listing_intent:
        for table_name, table_definition in catalog.get("tables", {}).items():
            entity_name = table_name.replace("_", " ").lower()

            entity_names = {
                entity_name,
                (
                    entity_name[:-1]
                    if entity_name.endswith("s")
                    else entity_name
                ),
            }

            entity_names.update(
                alias.replace("_", " ").strip().lower()
                for alias in table_definition.get("entity_aliases", [])
                if isinstance(alias, str) and alias.strip()
            )

            entity_pattern = (
                r"\b(?:"
                + "|".join(
                    re.escape(name)
                    for name in sorted(entity_names, key=len, reverse=True)
                    if name
                )
                + r")\b"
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
    ) - requested_distinct_dimensions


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

    # Identify date roles explicitly referenced by the question.
    matched_date_roles = [
        date_definition
        for date_definition in catalog.get("date_columns", {}).values()
        if any(
            re.search(
                rf"\b{re.escape(keyword.lower())}\b",
                question_normalised,
            )
            for keyword in date_definition.get("keywords", [])
        )
    ]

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

    grouped_dimension_tables = {
        available_dimensions[name].get("table")
        for name in requested_groupings
        if name in available_dimensions
    }

    for metric_name, definition in catalog["metrics"].items():

        if not _metric_semantics_are_valid(metric_name, catalog):
            continue

        # Related entity counts must be selected only through
        # the dedicated relationship-aware matching logic below.
        if definition.get("entity_count_scope") == "related":
            continue

        aggregation = definition.get("aggregation")
        calculation = definition.get("calculation")

        if (
            aggregation in {"count", "count_distinct"}
            and definition.get("table") in grouped_dimension_tables
            and metric_name == f"count_{definition.get('table')}"
        ):
            continue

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

        def metric_term_is_mentioned(term):
            def stem(word):
                if word.endswith("ies") and len(word) > 4:
                    return word[:-3] + "y"
                if word.endswith("ation") and len(word) > 6:
                    return word[:-5]
                if word.endswith("ated") and len(word) > 5:
                    return word[:-4]
                if word.endswith("ed") and len(word) > 4:
                    return word[:-2]
                if word.endswith("ing") and len(word) > 5:
                    return word[:-3]
                if word.endswith("s") and not word.endswith("ss"):
                    return word[:-1]
                return word

            target_stem = stem(term)

            question_terms = re.findall(
                r"[a-z0-9]+",
                question_normalised
            )

            return any(
                stem(word) == target_stem
                for word in question_terms
            )

        field_mentioned = bool(metric_terms) and all(
            metric_term_is_mentioned(term)
            for term in metric_terms
        )

        # Calculated expression metrics can also be identified
        # through their source columns.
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

        # Use source-column matching as a fallback only for numeric
        # aggregations. Count metrics can share identifiers while
        # representing different business meanings.
        if (
            not field_mentioned
            and aggregation in {"sum", "avg", "min", "max"}
            and aggregation_requested
        ):
            source_column = definition.get("column")

            if source_column:
                source_column_terms = re.findall(
                    r"[a-z0-9]+",
                    str(source_column).replace("_", " ").lower()
                )

                field_mentioned = bool(source_column_terms) and all(
                    re.search(
                        rf"\b{re.escape(term)}(?:s|es)?\b",
                        question_normalised
                    )
                    for term in source_column_terms
                )

        if field_mentioned and aggregation_requested:
            requested_metrics.append(metric_name)

    # Ranked grouped averages include an entity count as supporting context.
    # Resolve the count from the catalog using the selected average metric's table.
    ranked_average_intent = bool(re.search(
        r"\b(?:highest|lowest|top|bottom|rank(?:ed|ing)?)\b",
        question_normalised,
    ))

    if (
        ranked_average_intent
        and requested_groupings
        and len(requested_metrics) == 1
        and catalog["metrics"][requested_metrics[0]].get("aggregation") == "avg"
    ):
        average_table = catalog["metrics"][requested_metrics[0]].get("table")
        table_definition = catalog.get("tables", {}).get(
            average_table, {}
        )
        primary_key = table_definition.get("primary_key")

        count_candidates = [
            (name, definition)
            for name, definition in catalog["metrics"].items()
            if definition.get("table") == average_table
            and definition.get("aggregation") in {
                "count", "count_distinct"
            }
            and not definition.get("condition")
            and _metric_semantics_are_valid(name, catalog)
        ]

        supporting_count = next(
            (
                name
                for name, definition in count_candidates
                if definition.get("column") == primary_key
            ),
            None,
        )

        if supporting_count:
            requested_metrics.append(supporting_count)

    # Frequency rankings need a count metric for the table
    # containing the requested grouping dimension.
    if (
        frequency_ranking_intent
        and not requested_metrics
        and len(grouped_dimension_tables) == 1
    ):
        grouped_table = next(iter(grouped_dimension_tables))
        table_definition = catalog.get("tables", {}).get(
            grouped_table, {}
        )
        primary_key = table_definition.get("primary_key")

        count_candidates = [
            (name, definition)
            for name, definition in catalog["metrics"].items()
            if definition.get("table") == grouped_table
            and definition.get("aggregation") in {
                "count", "count_distinct"
            }
            and not definition.get("condition")
            and _metric_semantics_are_valid(name, catalog)
        ]

        selected_count = next(
            (
                name
                for name, definition in count_candidates
                if definition.get("column") == primary_key
            ),
            None,
        )

        if selected_count is None and count_candidates:
            selected_count = count_candidates[0][0]

        if selected_count:
            requested_metrics.append(selected_count)

    # Prefer a semantically matched conditional metric over an
    # equivalent unconditioned count of the same entity.
    # Preserve unconditioned counts for category comparisons.
    if not (comparison_filter_fields and requested_groupings):
        conditional_metrics = [
            name for name in requested_metrics
            if catalog["metrics"][name].get("condition")
        ]

        for conditional_name in conditional_metrics:
            conditional_definition = catalog["metrics"][conditional_name]

            requested_metrics = [
                name for name in requested_metrics
                if name == conditional_name
                or not (
                    catalog["metrics"][name].get("aggregation")
                    == conditional_definition.get("aggregation")
                    and catalog["metrics"][name].get("table")
                    == conditional_definition.get("table")
                    and catalog["metrics"][name].get("column")
                    == conditional_definition.get("column")
                    and not catalog["metrics"][name].get("condition")
                )
            ]

    # Infer a record count from a matched date role only when
    # the question has not already identified another metric.
    if not requested_metrics and matched_date_roles and not listing_intent:
        for date_role in matched_date_roles:
            role_table = date_role.get("table")
            role_column = date_role.get("column")

            table_definition = catalog.get("tables", {}).get(
                role_table, {}
            )
            primary_key = table_definition.get("primary_key")

            count_candidates = [
                (name, definition)
                for name, definition in catalog["metrics"].items()
                if definition.get("table") == role_table
                and definition.get("aggregation") in {
                    "count", "count_distinct"
                }
            ]

            # Prefer a count explicitly conditioned on this date column.
            selected_count = next(
                (
                    name
                    for name, definition in count_candidates
                    if definition.get("condition", {}).get("column")
                    == role_column
                ),
                None,
            )

            # Otherwise use the table's primary-key count.
            if selected_count is None:
                selected_count = next(
                    (
                        name
                        for name, definition in count_candidates
                        if definition.get("column") == primary_key
                        and not definition.get("condition")
                    ),
                    None,
                )

            if selected_count:
                requested_metrics.append(selected_count)
                break
    related_metric_matches = []

    for metric_name, definition in catalog["metrics"].items():

        if definition.get("entity_count_scope") != "related":
            continue

        related_table = definition.get("related_table", "")
        entity_table = definition.get("entity_table", "")

        # Do not count an entity that is already the grouping dimension.
        if entity_table in grouped_dimension_tables:
            continue

        related_terms = related_table.split("_")
        entity_terms = entity_table.split("_")

        if not all(
            metric_term_is_mentioned(term)
            for term in related_terms
        ):
            continue

        if not any(
            metric_term_is_mentioned(term)
            for term in entity_terms
        ):
            continue

        related_metric_matches.append(
            (metric_name, len(related_terms))
        )

    if related_metric_matches:
        best_specificity = max(
            specificity
            for _, specificity in related_metric_matches
        )

        requested_metrics = [
            metric_name
            for metric_name, specificity in related_metric_matches
            if specificity == best_specificity
    ]
    # For "which entities have multiple related records" questions, the
    # grouped entity's own row count is not the requested measure. Prefer the
    # catalog count metric for the related records instead.
    if (
        len(requested_metrics) > 1
        and requested_groupings
        and all(
            catalog["metrics"][name].get("aggregation")
            in {"count", "count_distinct"}
            for name in requested_metrics
        )
    ):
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

    # Keep valid metrics selected by the LLM as a fallback when
    # deterministic matching cannot recognise the question wording.
    llm_metrics = plan.get("metrics", [])

    valid_llm_metrics = [
        metric
        for metric in llm_metrics
        if isinstance(metric, str)
        and metric in catalog.get("metrics", {})
        and _metric_semantics_are_valid(metric, catalog)
    ]

    # For a general grouped breakdown, prefer an unconditioned count
    # when the LLM suggests a conditional count with an equivalent
    # table, column, and aggregation.
    if not requested_metrics and requested_groupings:
        fallback_metrics = []

        for metric in valid_llm_metrics:
            definition = catalog["metrics"][metric]
            aggregation = definition.get("aggregation")

            if (
                aggregation in {"count", "count_distinct"}
                and definition.get("condition")
            ):
                equivalent_metric = next(
                    (
                        candidate_name
                        for candidate_name, candidate_definition
                        in catalog["metrics"].items()
                        if candidate_name != metric
                        and candidate_definition.get("aggregation")
                        == aggregation
                        and candidate_definition.get("table")
                        == definition.get("table")
                        and candidate_definition.get("column")
                        == definition.get("column")
                        and not candidate_definition.get("condition")
                        and _metric_semantics_are_valid(
                            candidate_name, catalog
                        )
                    ),
                    None,
                )

                if equivalent_metric:
                    metric = equivalent_metric

            if metric not in fallback_metrics:
                fallback_metrics.append(metric)

        valid_llm_metrics = fallback_metrics

    plan["distinct_dimensions"] = sorted(
        requested_distinct_dimensions
    )

    if listing_intent:
        plan["query_type"] = "listing"
        plan["metrics"] = []
        plan["distinct_dimensions"] = []
    else:
        plan["query_type"] = "aggregation"

        if requested_distinct_dimensions:
            requested_metrics = [
                metric
                for metric in requested_metrics
                if catalog["metrics"][metric].get("aggregation")
                not in {"count", "count_distinct"}
            ]
            valid_llm_metrics = [
                metric
                for metric in valid_llm_metrics
                if catalog["metrics"][metric].get("aggregation")
                not in {"count", "count_distinct"}
            ]

        plan["metrics"] = (
            requested_metrics if requested_metrics else valid_llm_metrics
        )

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
            r"[$€£₹]?\s*(\d[\d,]*(?:\.\d+)?)\b",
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
        r"descending|ascending|alphabetically|most)\b",
        question_normalised,
    )) or frequency_ranking_intent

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

    highest_dimension_requested = False

    for dimension in requested_groupings:
        definition = catalog.get("dimensions", {}).get(dimension, {})

        grouping_terms = [
            dimension.replace("_", " ").lower()
        ]

        grouping_terms.extend(
            alias.replace("_", " ").lower()
            for alias in definition.get("aliases", [])
            if isinstance(alias, str) and alias.strip()
        )

        for term in grouping_terms:
            if re.search(
                rf"\bwhich\s+{re.escape(term)}"
                r"\s+has\s+the\s+(?:highest|largest|most|maximum|max)\b",
                question_normalised,
            ):
                highest_dimension_requested = True
                break

        if highest_dimension_requested:
            break

    if highest_dimension_requested:
        plan["limit"] = 1


    # Extract explicit limits from frequency-ranking questions.
    if frequency_ranking_intent:
        number_words = {
            "one": 1,
            "two": 2,
            "three": 3,
            "four": 4,
            "five": 5,
            "six": 6,
            "seven": 7,
            "eight": 8,
            "nine": 9,
            "ten": 10,
            "eleven": 11,
            "twelve": 12,
            "thirteen": 13,
            "fourteen": 14,
            "fifteen": 15,
            "sixteen": 16,
            "seventeen": 17,
            "eighteen": 18,
            "nineteen": 19,
            "twenty": 20,
        }

        number_pattern = (
            r"(?:\d+|" + "|".join(number_words) + r")"
        )

        limit_match = re.search(
            rf"\b(?:top|bottom)\s+({number_pattern})\b"
            rf"|\b({number_pattern})\s+most\s+"
            r"(?:common|frequent)\b",
            question_normalised,
        )

        if limit_match:
            raw_limit = next(
                group for group in limit_match.groups()
                if group is not None
            )
            plan["limit"] = (
                int(raw_limit)
                if raw_limit.isdigit()
                else number_words[raw_limit]
            )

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

        # Resolve date columns from table and column names
        # when explicit date-role metadata is unavailable.
        if not selected_date_column:
            matching_date_columns = set()

            for definition in catalog.get("dimensions", {}).values():
                if definition.get("transform") not in {
                    "year", "year_month", "quarter"
                }:
                    continue

                table_name = definition.get("table", "")
                column_name = definition.get("column", "")

                searchable_names = [
                    table_name.replace("_", " ").lower(),
                    column_name.replace("_", " ").lower(),
                ]

                if any(
                    name and re.search(
                        rf"\b{re.escape(name)}\b",
                        question_normalised,
                    )
                    for name in searchable_names
                ):
                    matching_date_columns.add(column_name)

            if len(matching_date_columns) == 1:
                selected_date_column = next(iter(matching_date_columns))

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
                filter_key = (field, "eq", (normalised_value,))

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

        # Ignore empty or null placeholders for requested groupings.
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

            if grouping_value in self_reference_names:
                continue

            if grouping_value in placeholder_filter_values:
                continue

        if operator == "in":
            if (
                not isinstance(value, list)
                or not value
                or any(
                    not isinstance(v, str) or not v.strip()
                    for v in value
                )
            ):
                raise ValueError(
                    f"Invalid multi-value filter for {field}."
                )

            if len({v.strip().lower() for v in value}) != len(value):
                raise ValueError(
                    f"Duplicate values in multi-value filter for {field}."
                )

            values_to_validate = value

        else:
            if value is None or isinstance(value, bool):
                raise ValueError(
                    f"Empty filter value detected for {field}."
                )

            if isinstance(value, str) and not value.strip():
                raise ValueError(
                    f"Empty filter value detected for {field}."
                )

            if not isinstance(value, str):
                raise ValueError(
                    f"Invalid filter value for {field}."
                )

            values_to_validate = [value]

        filter_definition = available_filters.get(field, {})

        allowed_values = filter_definition.get("allowed_values")

        if (
            filter_definition.get("type", "string") == "string"
            and not allowed_values
            and catalog.get("database")
        ):
            from sql.plan_compiler import get_distinct_values

            allowed_values = get_distinct_values(field, catalog)

        normalised_allowed_values = None

        if allowed_values:
            normalised_allowed_values = {
                re.sub(
                    r"[^a-z0-9]+", " ", str(v).lower()
                ).strip()
                for v in allowed_values
                if v is not None
            }

        normalised_values = []

        for current_value in values_to_validate:
            value_normalised = re.sub(
                r"[^a-z0-9]+", " ", current_value.lower()
            ).strip()

            if not value_normalised:
                raise ValueError("Invalid filter value.")

            if (
                normalised_allowed_values is not None
                and value_normalised not in normalised_allowed_values
            ):
                raise ValueError(
                    f"Invented filter: invalid categorical value "
                    f"{field} = {current_value}"
                )

            pattern = (
                rf"(?<![a-z0-9]){re.escape(value_normalised)}(?![a-z0-9])"
            )

            if not re.search(pattern, question_normalised):
                raise ValueError(
                    f"Invented filter detected: {field} = {current_value}"
                )

            normalised_values.append(value_normalised)

        filter_key = (
            field,
            operator,
            tuple(normalised_values),
        )

        if filter_key not in seen:
            seen.add(filter_key)
            validated_filters.append(item)

    plan["filters"] = validated_filters

    return plan
