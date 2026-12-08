
import json
import re
from pathlib import Path


CATALOG_PATH = Path(__file__).parent / "sample_dataset.json"


def load_catalog(path=None):
    """Load and validate a dataset catalog."""

    if path is None:
        path = CATALOG_PATH

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Catalog not found: {path}"
        )

    with open(path, "r", encoding="utf-8") as file:
        catalog = json.load(file)

    validate_catalog(catalog)

    return catalog


def validate_catalog(catalog):
    """Validate the basic catalog structure."""

    if not isinstance(catalog, dict):
        raise ValueError("Catalog must be a JSON object.")

    required_sections = [
        "tables",
        "joins",
        "metrics",
        "dimensions",
        "filters",
        "default_settings"
    ]

    for section in required_sections:
        if section not in catalog:
            raise ValueError(
                f"Missing catalog section: {section}"
            )

    if not isinstance(catalog["tables"], dict):
        raise ValueError("Tables must be an object.")

    if not isinstance(catalog["joins"], list):
        raise ValueError("Joins must be a list.")

    if not isinstance(catalog["metrics"], dict):
        raise ValueError("Metrics must be an object.")

    if not isinstance(catalog["dimensions"], dict):
        raise ValueError("Dimensions must be an object.")

    if not isinstance(catalog["filters"], dict):
        raise ValueError("Filters must be an object.")

    for table_name, table in catalog["tables"].items():
        if not isinstance(table, dict):
            raise ValueError(f"Invalid table: {table_name}")

        if not isinstance(table.get("columns"), dict):
            raise ValueError(
                f"Invalid columns in table: {table_name}"
            )

        if table.get("primary_key") not in table["columns"]:
            raise ValueError(
                f"Invalid primary key in table: {table_name}"
            )

    def validate_identifier(value, description):
        if not isinstance(value, str) or not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]*", value
        ):
            raise ValueError(f"Invalid {description}: {value}")

    # Validate table names, aliases, and columns.
    used_aliases = set()

    for table_name, table in catalog["tables"].items():
        validate_identifier(table_name, "table name")

        alias = table.get("alias")

        if not alias:
            raise ValueError(f"Missing alias for table: {table_name}")

        validate_identifier(alias, f"table alias for {table_name}")

        if alias in used_aliases:
            raise ValueError(f"Duplicate table alias: {alias}")

        used_aliases.add(alias)

        for column_name in table["columns"]:
            validate_identifier(column_name, "column name")

    # Validate joins.
    for join in catalog["joins"]:
        if not isinstance(join, dict):
            raise ValueError("Invalid join definition.")

        for key in (
            "left_table", "left_column",
            "right_table", "right_column"
        ):
            if key not in join:
                raise ValueError(f"Join is missing {key}.")

        left_table = join["left_table"]
        right_table = join["right_table"]

        if left_table not in catalog["tables"]:
            raise ValueError(f"Unknown join table: {left_table}")

        if right_table not in catalog["tables"]:
            raise ValueError(f"Unknown join table: {right_table}")

        if join["left_column"] not in catalog["tables"][left_table]["columns"]:
            raise ValueError("Unknown left join column.")

        if join["right_column"] not in catalog["tables"][right_table]["columns"]:
            raise ValueError("Unknown right join column.")

        if join.get("type", "inner").lower() not in (
            "inner", "left"
        ):
            raise ValueError("Unsupported join type.")

    # Validate metrics.
    allowed_aggregations = {
        "count", "count_distinct", "sum", "avg", "min", "max"
    }

    for metric_name, metric in catalog["metrics"].items():
        if not isinstance(metric, dict):
            raise ValueError(f"Invalid metric: {metric_name}")

        approval_status = metric.get("approval_status")

        if (
            approval_status is not None
            and approval_status not in {"pending", "approved", "rejected"}
        ):
            raise ValueError(
                f"Invalid approval status: {metric_name}"
            )

        if (
            "aggregation" in metric
            and metric.get("calculation") != "expression"
        ):
            if metric["aggregation"] not in allowed_aggregations:
                raise ValueError(
                    f"Unsupported aggregation: {metric_name}"
                )

            table = metric.get("table")
            column = metric.get("column")

            if table not in catalog["tables"]:
                raise ValueError(f"Unknown metric table: {table}")

            if column not in catalog["tables"][table]["columns"]:
                raise ValueError(f"Unknown metric column: {column}")

            condition = metric.get("condition")

            if condition is not None:
                if not isinstance(condition, dict):
                    raise ValueError(
                        f"Invalid metric condition: {metric_name}"
                    )

                condition_column = condition.get("column")

                if condition_column not in catalog["tables"][table]["columns"]:
                    raise ValueError(
                        f"Unknown condition column in metric: {metric_name}"
                    )

                operator = condition.get("operator")

                if operator == "eq":
                    if "value" not in condition:
                        raise ValueError(
                            f"Missing condition value in metric: {metric_name}"
                        )

                elif operator == "is_not_null":
                    pass

                else:
                    raise ValueError(
                        f"Unsupported metric condition: {metric_name}"
                    )

        elif metric.get("calculation") == "ratio":
            if metric.get("numerator") not in catalog["metrics"]:
                raise ValueError(f"Invalid numerator: {metric_name}")

            if metric.get("denominator") not in catalog["metrics"]:
                raise ValueError(f"Invalid denominator: {metric_name}")

        elif metric.get("calculation") == "expression":
            table_name = metric.get("table")
            expression = metric.get("expression")
            aggregation = metric.get("aggregation")
            approval_status = metric.get("approval_status")
            columns = metric.get("columns")

            if table_name not in catalog["tables"]:
                raise ValueError(
                    f"Unknown table in calculated metric: {metric_name}"
                )

            if aggregation not in {"sum", "avg", "min", "max"}:
                raise ValueError(
                    f"Unsupported aggregation: {metric_name}"
                )

            if approval_status not in {"pending", "approved", "rejected"}:
                raise ValueError(
                    f"Invalid approval status: {metric_name}"
                )

            if not isinstance(columns, list) or not columns:
                raise ValueError(
                    f"Invalid calculated metric columns: {metric_name}"
                )

            from ingestion.calculated_metrics import (
                validate_calculated_expression,
            )

            table = catalog["tables"][table_name]
            semantic_profiles = table.get("semantic_profiles", {})

            allowed_columns = {
                column_name
                for column_name, data_type in table["columns"].items()
                if data_type in ("integer", "number")
                and semantic_profiles.get(column_name, {}).get("role")
                == "measure"
                and semantic_profiles.get(column_name, {})
                .get("field_approval", {})
                .get("role")
                == "approved"
            }

            validated = validate_calculated_expression(
                expression,
                allowed_columns,
            )

            if set(validated["columns"]) != set(columns):
                raise ValueError(
                    f"Calculated metric column mismatch: {metric_name}"
                )

        else:
            raise ValueError(f"Unsupported calculation: {metric_name}")

    # Validate dimensions and filters.
    for section in ("dimensions", "filters"):
        for name, definition in catalog[section].items():
            table = definition.get("table")
            column = definition.get("column")

            if table not in catalog["tables"]:
                raise ValueError(f"Unknown table in {section}: {name}")

            if column not in catalog["tables"][table]["columns"]:
                raise ValueError(f"Unknown column in {section}: {name}")

            if section == "dimensions":
                transform = definition.get("transform")

                if transform not in (None, "year", "year_month", "quarter"):
                    raise ValueError(
                        f"Unsupported dimension transform: {name}"
                    )

            if section == "filters":
                if not isinstance(definition.get("operators"), list):
                    raise ValueError(
                        f"Invalid filter operators: {name}"
                    )

                allowed_operators = {
                    "eq", "ne", "gt", "gte", "lt", "lte",
                    "contains", "in"
                }

                if not set(definition["operators"]).issubset(
                    allowed_operators
                ):
                    raise ValueError(
                        f"Unsupported filter operator: {name}"
                    )

    # Validate optional date-column metadata.
    date_columns = catalog.get("date_columns", {})

    if not isinstance(date_columns, dict):
        raise ValueError("Date columns must be an object.")

    for date_name, definition in date_columns.items():
        if not isinstance(definition, dict):
            raise ValueError(
                f"Invalid date-column definition: {date_name}"
            )

        table = definition.get("table")
        column = definition.get("column")
        keywords = definition.get("keywords")

        if table not in catalog["tables"]:
            raise ValueError(
                f"Unknown table in date column: {date_name}"
            )

        if column not in catalog["tables"][table]["columns"]:
            raise ValueError(
                f"Unknown column in date column: {date_name}"
            )

        if not isinstance(keywords, list) or not keywords:
            raise ValueError(
                f"Date-column keywords must be a non-empty list: {date_name}"
            )

        if not all(
            isinstance(keyword, str) and keyword.strip()
            for keyword in keywords
        ):
            raise ValueError(
                f"Invalid date-column keyword: {date_name}"
            )

    return True