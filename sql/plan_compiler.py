
"""Compile validated business query plans into read-only SQLite SQL."""

import sqlite3
from datetime import datetime
from pathlib import Path
import math

from catalog.catalog_loader import load_catalog, validate_catalog
from sql.text_to_sql import sql_literal, validate_sql
from ingestion.calculated_metrics import compile_calculated_expression
from sql.query_plan import _with_entity_count_capabilities

def get_catalog(catalog_path=None):
    """Load the default catalog or a specified dataset catalog."""
    if catalog_path is None:
        return load_catalog()

    return load_catalog(catalog_path)

def get_distinct_values(field, catalog):
    """Fetch distinct non-null values for a catalog-defined filter."""

    definition = catalog["filters"].get(field)

    if not definition:
        raise ValueError(f"Unsupported filter field: {field}")

    database = catalog.get("database", {})

    if database.get("type") != "sqlite":
        raise ValueError("Only SQLite databases are currently supported.")

    database_path = Path(database["file"])

    if not database_path.is_absolute():
        project_root = Path(__file__).resolve().parents[1]
        database_path = project_root / database_path

    if not database_path.exists():
        raise FileNotFoundError(
            f"Database not found: {database_path}"
        )

    table = definition["table"]
    column = definition["column"]

    query = (
        f'SELECT DISTINCT "{column}" '
        f'FROM "{table}" '
        f'WHERE "{column}" IS NOT NULL '
        f'ORDER BY "{column}"'
    )

    connection = sqlite3.connect(str(database_path))

    try:
        rows = connection.execute(query).fetchall()
    finally:
        connection.close()

    return [str(row[0]) for row in rows]


def get_table_alias(table_name, catalog=None):
    if catalog is None:
        catalog = get_catalog()

    table = catalog["tables"].get(table_name)

    if not table:
        raise ValueError(f"Unsupported table: {table_name}")

    alias = table.get("alias")

    if not alias:
        raise ValueError(f"Missing alias for table: {table_name}")

    return alias


def get_column_expression(table, column, catalog=None):
    alias = get_table_alias(table, catalog)
    return f"{alias}.{column}"

def get_date_expression(date_column, catalog):
    if not date_column:
        date_column = catalog["default_settings"].get(
            "default_date_column"
        )

    if not date_column:
        raise ValueError("Date column is not configured.")

    matching_tables = [
        table_name
        for table_name, table in catalog["tables"].items()
        if date_column in table["columns"]
    ]

    if len(matching_tables) != 1:
        raise ValueError(
            f"Date column '{date_column}' must belong to exactly one table."
        )

    table_name = matching_tables[0]

    return get_column_expression(
        table_name,
        date_column,
        catalog
    )


def get_dimension_expression(name, catalog):
    definition = catalog["dimensions"].get(name)

    if not definition:
        raise ValueError(f"Unsupported dimension: {name}")

    expression = get_column_expression(
        definition["table"],
        definition["column"],
        catalog
    )

    transform = definition.get("transform")

    if transform == "year":
        return f"SUBSTR({expression}, 1, 4)"

    if transform == "year_month":
        return f"SUBSTR({expression}, 1, 7)"

    if transform == "quarter":
        return (
            f"SUBSTR({expression}, 1, 4) || '-Q' || "
            f"(CAST(((CAST(SUBSTR({expression}, 6, 2) AS INTEGER) - 1) / 3) "
            "AS INTEGER) + 1)"
        )

    return expression

def get_metric_expression(name, catalog, params):
    metric = catalog["metrics"].get(name)

    if not metric:
        raise ValueError(f"Unsupported metric: {name}")

    approval_status = metric.get("approval_status")

    if (
        approval_status is not None
        and approval_status != "approved"
    ):
        raise ValueError(
            f"Metric '{name}' must be approved before execution."
        )

    approval_status = metric.get("approval_status")

    if (
        approval_status is not None
        and approval_status != "approved"
    ):
        raise ValueError(
            f"Metric '{name}' must be approved before execution."
        )

    if metric.get("calculation") == "ratio":
        numerator = get_metric_expression(
            metric["numerator"], catalog, params
        )
        denominator = get_metric_expression(
            metric["denominator"], catalog, params
        )

        multiplier = metric.get("multiplier", 1)
        rounding = metric.get("round", 2)

        return (
            f"ROUND({multiplier} * ({numerator}) / "
            f"NULLIF(({denominator}), 0), {rounding})"
        )
    if metric.get("calculation") == "expression":
        if metric.get("approval_status") != "approved":
            raise ValueError(
                f"Calculated metric '{name}' must be approved before execution."
            )

        compiled = compile_calculated_expression(
            expression=metric["expression"],
            table_name=metric["table"],
            catalog=catalog,
        )

        aggregation_functions = {
            "sum": "SUM",
            "avg": "AVG",
            "min": "MIN",
            "max": "MAX",
        }

        function = aggregation_functions.get(metric["aggregation"])

        if function is None:
            raise ValueError(
                f"Unsupported aggregation for calculated metric: {name}"
            )

        return f"{function}({compiled['sql']})"
    table = metric["table"]
    column = metric["column"]

    expression = get_column_expression(table, column, catalog)
    aggregation = metric["aggregation"]

    aggregation_functions = {
        "count": "COUNT",
        "count_distinct": "COUNT",
        "sum": "SUM",
        "avg": "AVG",
        "min": "MIN",
        "max": "MAX"
    }

    if aggregation not in aggregation_functions:
        raise ValueError(f"Unsupported aggregation: {aggregation}")

    function = aggregation_functions[aggregation]
    condition = metric.get("condition")

    if condition:
        if not isinstance(condition, dict):
            raise ValueError(f"Invalid condition for metric: {name}")

        condition_column = get_column_expression(
            table, condition["column"], catalog
        )

        operator = condition.get("operator")

        if operator == "is_not_null":
            expression = (
                f"CASE WHEN {condition_column} IS NOT NULL "
                f"THEN {expression}"
            )

            if aggregation == "sum":
                expression += " ELSE 0"

            expression += " END"

            if aggregation == "count_distinct":
                return f"COUNT(DISTINCT {expression})"

            return f"{function}({expression})"

        if operator == "eq":
            params.append(condition["value"])

            if aggregation == "count_distinct":
                expression = (
                    f"CASE WHEN {condition_column} = ? "
                    f"THEN {expression} END"
                )
                return f"COUNT(DISTINCT {expression})"

            expression = (
                f"CASE WHEN {condition_column} = ? "
                f"THEN {expression}"
            )

            if aggregation == "sum":
                expression += " ELSE 0"

            expression += " END"

        else:
            raise ValueError(f"Unsupported metric condition operator: {operator}")

    elif aggregation == "count_distinct":
        expression = f"DISTINCT {expression}"

    return f"{function}({expression})"
def get_metric_tables(name, catalog):
    metric = catalog["metrics"].get(name)

    if not metric:
        raise ValueError(f"Unsupported metric: {name}")

    if metric.get("calculation") == "ratio":
        return (
            get_metric_tables(metric["numerator"], catalog)
            | get_metric_tables(metric["denominator"], catalog)
        )

    return {metric["table"]}
def _validate_metric_semantics(name, catalog):
    """Reject aggregations that conflict with approved semantic profiles."""

    metric = catalog["metrics"][name]

    # Ratio metrics are governed by their component metrics.
    if metric.get("calculation") == "ratio":
        _validate_metric_semantics(metric["numerator"], catalog)
        _validate_metric_semantics(metric["denominator"], catalog)
        return
    if metric.get("calculation") == "expression":
        if metric.get("approval_status") != "approved":
            raise ValueError(
                f"Calculated metric '{name}' must be approved before execution."
            )
        return
    table_name = metric.get("table")
    column_name = metric.get("column")
    aggregation = metric.get("aggregation")

    # Only validate generated numeric aggregations.
    if aggregation not in ("sum", "avg", "min", "max"):
        return

    table = catalog["tables"].get(table_name, {})
    semantic_profiles = table.get("semantic_profiles", {})
    profile = semantic_profiles.get(column_name, {})

    field_approval = profile.get("field_approval", {})

    # Pending semantic decisions must not influence execution.
    if field_approval.get("role") == "approved":
        role = profile.get("role")

        if role != "measure":
            raise ValueError(
                f"Metric '{name}' cannot be used because "
                f"column '{column_name}' is approved as '{role}', "
                "not as a measure."
            )

    # Summing percentages is not a valid default aggregation.
    if (
        aggregation == "sum"
        and field_approval.get("percentage_scale") == "approved"
        and profile.get("percentage_scale") is not None
    ):
        raise ValueError(
            f"Metric '{name}' cannot sum a percentage column."
        )

def build_from_clause(required_tables, catalog):
    if not required_tables:
        raise ValueError("At least one table is required.")

    tables = catalog["tables"]
    configured_root = catalog["default_settings"].get("root_table")

    # Build an undirected join graph.
    graph = {table_name: [] for table_name in tables}

    for join in catalog["joins"]:
        left = join["left_table"]
        right = join["right_table"]

        graph[left].append((right, join, True))
        graph[right].append((left, join, False))

    # Prefer a required table as the starting point.
    candidates = list(required_tables)

    if configured_root in tables and configured_root not in candidates:
        candidates.append(configured_root)

    best_result = None

    # Try each candidate root and find a valid join path.
    for candidate_root in candidates:
        joined_tables = {candidate_root}
        queue = [candidate_root]
        join_sql = []

        while queue and not required_tables.issubset(joined_tables):
            current = queue.pop(0)

            for neighbor, join, forward in graph[current]:
                if neighbor in joined_tables:
                    continue

                join_type = join.get("type", "inner").upper()

                if join_type not in ("INNER", "LEFT"):
                    raise ValueError(
                        f"Unsupported join type: {join_type}"
                    )

                if not forward and join_type == "LEFT":
                    continue

                left_table = join["left_table"]
                right_table = join["right_table"]

                left_alias = get_table_alias(left_table, catalog)
                right_alias = get_table_alias(right_table, catalog)

                if forward:
                    target_table = right_table
                    target_alias = right_alias
                    on_condition = (
                        f"{left_alias}.{join['left_column']} = "
                        f"{right_alias}.{join['right_column']}"
                    )
                else:
                    target_table = left_table
                    target_alias = left_alias
                    on_condition = (
                        f"{right_alias}.{join['right_column']} = "
                        f"{left_alias}.{join['left_column']}"
                    )

                join_sql.append(
                    f"{join_type} JOIN {target_table} {target_alias} "
                    f"ON {on_condition}"
                )

                joined_tables.add(neighbor)
                queue.append(neighbor)

                if required_tables.issubset(joined_tables):
                    break

        if required_tables.issubset(joined_tables):
            score = (
                0
                if candidate_root == configured_root
                and candidate_root in required_tables
                else 1,
                len(join_sql),
                0 if candidate_root in required_tables else 1,
            )

            if best_result is None or score < best_result[0]:
                best_result = (
                    score,
                    candidate_root,
                    join_sql,
                )

    if best_result is None:
        raise ValueError(
            f"Unable to resolve joins for tables: {required_tables}"
        )

    _, root_table, join_sql = best_result

    from_clause = (
        f"FROM {root_table} {get_table_alias(root_table, catalog)}"
    )

    if join_sql:
        from_clause += "\n" + "\n".join(join_sql)

    return from_clause


def _normalise_value(field, value, catalog):
    """Validate and normalise a catalog-defined filter value."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Invalid value for filter: {field}")

    value = value.strip()
    definition = catalog["filters"].get(field)

    if not definition:
        raise ValueError(f"Unsupported filter field: {field}")

    allowed_values = definition.get("allowed_values")

    if allowed_values:
        matches = [
            item for item in allowed_values
            if item.lower() == value.lower()
        ]

        if not matches:
            if field == "status":
                raise ValueError(f"Unknown order status: {value}")

            raise ValueError(f"Unknown {field} value: {value}")

        return matches[0]

    field_type = definition.get("type", "string")

    if field_type == "integer":
        try:
            return int(value)
        except ValueError as exc:
            raise ValueError(
                f"Invalid integer value for {field}."
            ) from exc

    if field_type == "number":
        try:
            number = float(value)
        except ValueError as exc:
            raise ValueError(
                f"Invalid numeric value for {field}."
            ) from exc

        if not math.isfinite(number):
            raise ValueError(f"Invalid numeric value for {field}.")

        return number

    available = get_distinct_values(field, catalog)

    matches = [
        item for item in available
        if item.lower() == value.lower()
    ]

    if not matches:
        if field == "status":
            raise ValueError(f"Unknown order status: {value}")

        raise ValueError(f"Unknown {field} value: {value}")

    return matches[0]


def _validate_period(period):
    if not isinstance(period, dict):
        raise ValueError("Each period must be an object.")

    start = period.get("start_date")
    end = period.get("end_date")

    if not isinstance(start, str) or not isinstance(end, str):
        raise ValueError("Period dates must be strings.")

    try:
        datetime.strptime(start, "%Y-%m-%d")
    except ValueError:
        raise ValueError("Invalid period start date.")

    try:
        datetime.strptime(end, "%Y-%m-%d")
    except ValueError:
        raise ValueError("Invalid period end date.")

    if start >= end:
        raise ValueError("Period end date must be after start date.")

    return start, end


def compile_query_plan(plan, catalog=None):
    """Validate a query plan and compile it into read-only SQLite SQL."""

    if not isinstance(plan, dict):
        raise ValueError("Query plan must be a JSON object.")
    
    if catalog is None:
        catalog = get_catalog()
    else:
        validate_catalog(catalog)
    catalog = _with_entity_count_capabilities(catalog)

    settings = catalog["default_settings"]
    max_limit = settings.get("max_limit", 500)
    default_limit = settings.get("default_limit", max_limit)

    if (
        isinstance(max_limit, bool)
        or not isinstance(max_limit, int)
        or max_limit < 1
    ):
        raise ValueError("Catalog max_limit must be a positive integer.")

    if (
        isinstance(default_limit, bool)
        or not isinstance(default_limit, int)
        or not 1 <= default_limit <= max_limit
    ):
        raise ValueError("Catalog default_limit must be between 1 and max_limit.")
    query_type = plan.get("query_type", "aggregation")

    if query_type not in ("aggregation", "listing"):
        raise ValueError("Query type must be aggregation or listing.")

    metrics = plan.get("metrics")
    filters = plan.get("filters")
    dimensions = plan.get("dimensions")
    distinct_dimensions = plan.get("distinct_dimensions", [])
    periods = plan.get("periods")
    order_by = plan.get("order_by")
    limit = plan.get("limit")
    having = plan.get("having", [])
    non_null_dimensions = plan.get("non_null_dimensions", [])

    if not isinstance(metrics, list):
        raise ValueError("Metrics must be a list.")

    if (
        query_type == "aggregation"
        and not metrics
        and not distinct_dimensions
    ):
        raise ValueError(
            "Aggregation queries must contain a metric or distinct dimension."
        )

    if query_type == "listing" and distinct_dimensions:
        raise ValueError(
            "Listing queries cannot contain distinct dimensions."
        )
    if query_type == "listing" and metrics:
        raise ValueError("Listing queries must not contain aggregation metrics.")

    def is_aggregate_metric(metric_name, seen=None):
        if seen is None:
            seen = set()

        if metric_name in seen:
            return False

        metric = catalog["metrics"].get(metric_name)
        if not isinstance(metric, dict):
            return False

        seen = seen | {metric_name}

        aggregation_types = {
            "sum", "avg", "min", "max",
            "count", "count_distinct",
        }

        if metric.get("aggregation") in aggregation_types:
            return True

        calculation = metric.get("calculation")

        if calculation == "ratio":
            dependencies = [
                metric.get("numerator"),
                metric.get("denominator"),
            ]
            return any(
                isinstance(dependency, str)
                and is_aggregate_metric(dependency, seen)
                for dependency in dependencies
            )

        if calculation == "expression":
            return metric.get("aggregation") in aggregation_types

        return False

    if query_type == "listing":
        for item in order_by:
            if isinstance(item, dict):
                field = item.get("field")

                if is_aggregate_metric(field):
                    raise ValueError(
                        "Listing queries cannot order by aggregate metrics."
                    )


    if query_type == "listing" and not dimensions:
        raise ValueError("Listing queries must contain at least one dimension.")

    if not isinstance(filters, list):
        raise ValueError("Filters must be a list.")

    if not isinstance(dimensions, list):
        raise ValueError("Dimensions must be a list.")

    if not isinstance(periods, list):
        raise ValueError("Periods must be a list.")

    if not isinstance(order_by, list):
        raise ValueError("Order_by must be a list.")

    if not isinstance(having, list):
        raise ValueError("Having must be a list.")

    if not isinstance(non_null_dimensions, list):
        raise ValueError("Non-null dimensions must be a list.")

    if not isinstance(distinct_dimensions, list):
        raise ValueError("Distinct dimensions must be a list.")

    if any(
        not isinstance(dimension, str)
        or dimension not in catalog["dimensions"]
        for dimension in distinct_dimensions
    ):
        raise ValueError("Unsupported distinct dimension.")

    if len(set(distinct_dimensions)) != len(distinct_dimensions):
        raise ValueError("Duplicate distinct dimensions are not allowed.")

    if len(set(metrics)) != len(metrics):
        raise ValueError("Duplicate metrics are not allowed.")

    if len(set(dimensions)) != len(dimensions):
        raise ValueError("Duplicate dimensions are not allowed.")

    for metric in metrics:
        if metric not in catalog["metrics"]:
            raise ValueError(f"Unsupported metric: {metric}")

    for dimension in dimensions:
        if dimension not in catalog["dimensions"]:
            raise ValueError(f"Unsupported dimension: {dimension}")

    if (
        len(set(non_null_dimensions)) != len(non_null_dimensions)
        or any(dimension not in dimensions for dimension in non_null_dimensions)
    ):
        raise ValueError("Non-null dimensions must be selected dimensions.")

    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("Limit must be an integer or null.")

        if not 1 <= limit <= max_limit:
            raise ValueError(f"Limit must be between 1 and {max_limit}.")

    where_parts = []
    select_parts = []
    group_parts = []
    having_parts = []
    having_values = []
    params = []

    required_tables = set()

    for dimension in dimensions:
        definition = catalog["dimensions"][dimension]
        expression = get_dimension_expression(dimension, catalog)

        select_parts.append(f"{expression} AS {dimension}")

        if query_type == "aggregation":
            group_parts.append(expression)

        required_tables.add(definition["table"])

        if dimension in non_null_dimensions:
            where_parts.append(f"{expression} IS NOT NULL")

    for metric in metrics:
        _validate_metric_semantics(metric, catalog)

        expression = get_metric_expression(metric, catalog, params)
        select_parts.append(f"{expression} AS {metric}")
        required_tables.update(get_metric_tables(metric, catalog))

        condition = catalog["metrics"][metric].get("condition")

        if (
            condition
            and condition.get("operator") == "is_not_null"
        ):
            having_parts.append(f"{metric} > 0")

    for dimension in distinct_dimensions:
        definition = catalog["dimensions"][dimension]
        expression = get_dimension_expression(dimension, catalog)

        select_parts.append(
            f"COUNT(DISTINCT {expression}) AS distinct_{dimension}"
        )

        required_tables.add(definition["table"])

    for item in having:
        if not isinstance(item, dict):
            raise ValueError("Each having condition must be an object.")
        metric = item.get("metric")
        operator = item.get("operator")
        value = item.get("value")
        if metric not in metrics or operator not in {"gt", "gte", "lt", "lte", "eq"}:
            raise ValueError("Unsupported having condition.")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Having values must be numeric.")
        having_operator = {"gt": ">", "gte": ">=", "lt": "<", "lte": "<=", "eq": "="}[operator]
        having_parts.append(f"{metric} {having_operator} ?")
        having_values.append(value)

    for item in filters:
        if not isinstance(item, dict):
            raise ValueError("Each filter must be an object.")

        field = item.get("field")
        operator = item.get("operator")
        value = item.get("value")

        definition = catalog["filters"].get(field)

        if not definition:
            raise ValueError(f"Unsupported filter field: {field}")

        field_type = definition.get("type", "string")

        if operator not in definition.get("operators", []):
            if not (operator == "in" and field_type == "string"):
                raise ValueError(
                    f"Unsupported filter operator: {operator}"
                )

        expression = get_column_expression(
            definition["table"],
            definition["column"],
            catalog
        )

        if operator == "in":
            if (
                field_type != "string"
                or not isinstance(value, list)
                or not value
                or any(
                    not isinstance(v, str) or not v.strip()
                    for v in value
                )
            ):
                raise ValueError(
                    f"Invalid multi-value filter for {field}."
                )

            normalised_values = [
                _normalise_value(field, v, catalog)
                for v in value
            ]

            placeholders = ", ".join(
                "LOWER(?)" for _ in normalised_values
            )

            where_parts.append(
                f"LOWER({expression}) IN ({placeholders})"
            )

            params.extend(normalised_values)

        else:
            normalised = _normalise_value(field, value, catalog)

            operator_sql = {
                "eq": "=",
                "ne": "!=",
                "gt": ">",
                "gte": ">=",
                "lt": "<",
                "lte": "<=",
            }

            if operator not in operator_sql:
                raise ValueError(
                    f"Unsupported filter operator: {operator}"
                )

            if field_type == "string":
                where_parts.append(
                    f"LOWER({expression}) "
                    f"{operator_sql[operator]} LOWER(?)"
                )
            else:
                where_parts.append(
                    f"{expression} {operator_sql[operator]} ?"
                )

            params.append(normalised)

        required_tables.add(definition["table"])

    if len(periods) > 1:
        raise ValueError(
            "Multiple comparison periods are not supported by this compiler yet."
        )

    if periods:
        start, end = _validate_period(periods[0])

        date_column = periods[0].get("date_column")

        date_expression = get_date_expression(
            date_column,
            catalog
        )

        where_parts.append(
            f"{date_expression} >= ? "
            f"AND {date_expression} < ?"
        )
        params.extend([start, end])

        if not date_column:
            date_column = catalog["default_settings"].get(
                "default_date_column"
            )

        matching_tables = [
            table_name
            for table_name, table in catalog["tables"].items()
            if date_column in table["columns"]
        ]

        if len(matching_tables) != 1:
            raise ValueError(
                f"Date column '{date_column}' must belong to exactly one table."
            )

        required_tables.add(matching_tables[0])

    for item in order_by:
        if not isinstance(item, dict):
            raise ValueError("Each order_by item must be an object.")

        field = item.get("field")
        direction = item.get("direction")

        if field not in catalog["metrics"] and field not in catalog["dimensions"]:
            raise ValueError(f"Unsupported ranking field: {field}")

        if direction not in ("ASC", "DESC"):
            raise ValueError("Invalid ranking direction.")

        if field in catalog["metrics"]:
            required_tables.update(get_metric_tables(field, catalog))
        else:
            required_tables.add(catalog["dimensions"][field]["table"])

    params.extend(having_values)
    from_clause = build_from_clause(required_tables, catalog)

    select_keyword = "SELECT "

    sql = (
        select_keyword
        + ", ".join(select_parts)
        + "\n"
        + from_clause
    )

    if where_parts:
        sql += "\nWHERE " + "\nAND ".join(where_parts)

    if group_parts:
        sql += "\nGROUP BY " + ", ".join(group_parts)

    if having_parts:
        sql += "\nHAVING " + " AND ".join(having_parts)

    if order_by:
        order_parts = []

        for item in order_by:
            field = item["field"]
            direction = item["direction"]

            if field in catalog["metrics"]:
                expression = get_metric_expression(field, catalog, params)
            else:
                expression = get_dimension_expression(field, catalog)

            order_parts.append(f"{expression} {direction}")

        sql += "\nORDER BY " + ", ".join(order_parts)

    if limit is not None:
        sql += f"\nLIMIT {limit}"
    else:
        sql += f"\nLIMIT {default_limit}"

    validate_sql(sql)
    return sql, params
