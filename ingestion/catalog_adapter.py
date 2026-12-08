
"""Convert a profiled dataset into the query engine's catalog format."""

import re

from catalog.catalog_loader import validate_catalog


def _safe_identifier(value):
    """Convert a name into a valid, lowercase SQL-style identifier."""
    value = re.sub(r"[^a-zA-Z0-9_]", "_", str(value).strip().lower())
    value = re.sub(r"_+", "_", value).strip("_")

    if not value:
        raise ValueError("Could not create a valid identifier.")

    if value[0].isdigit():
        value = f"table_{value}"

    return value


def _column_type(profile):
    """Map profiler data types to query-catalog data types."""
    data_type = str(profile.get("data_type", "text")).lower()

    if data_type in ("integer", "int"):
        return "integer"

    if data_type in ("float", "numeric", "number", "decimal"):
        return "number"

    if data_type in ("datetime", "date", "timestamp"):
        return "date"

    return "string"


def _choose_primary_key(table_name, table_profile, confirmed):
    """Choose a safe primary key using profiler output or confirmation."""
    columns = table_profile.get("columns", {})
    explicit = confirmed.get(table_name)

    if explicit:
        if explicit not in columns:
            raise ValueError(
                f"Confirmed primary key '{explicit}' "
                f"does not exist in table '{table_name}'."
            )

        profile = columns[explicit]
        row_count = table_profile.get("row_count", 0)
        missing_count = profile.get("missing_count")
        unique_count = profile.get("unique_count")

        if missing_count != 0:
            raise ValueError(
                f"Confirmed primary key '{explicit}' in table "
                f"'{table_name}' contains missing values."
            )

        if unique_count != row_count:
            raise ValueError(
                f"Confirmed primary key '{explicit}' in table "
                f"'{table_name}' must contain unique values."
            )

        return explicit

    candidates = table_profile.get("primary_key_candidates", [])

    if isinstance(candidates, str):
        candidates = [candidates]

    for candidate in candidates:
        profile = columns.get(candidate, {})

        if (
            profile.get("primary_key_candidate") is True
            and profile.get("missing_count", 0) == 0
            and profile.get("unique_count") == table_profile.get("row_count")
        ):
            return candidate

    raise ValueError(
        f"No reliable primary key found for table '{table_name}'. "
        "Please confirm its primary key before building the catalog."
    )


def _make_aliases(table_names):
    """Generate safe, unique aliases for all tables."""
    return {
        table_name: f"t{index}"
        for index, table_name in enumerate(table_names, start=1)
    }


def _make_unique_name(name, existing):
    """Avoid collisions between generated dimension/filter names."""
    candidate = _safe_identifier(name)
    result = candidate
    index = 2

    while result in existing:
        result = f"{candidate}_{index}"
        index += 1

    return result


def build_query_catalog(
    generated_catalog,
    dataset_name="Uploaded Dataset",
    confirmed_primary_keys=None,
    database_file="business.db",
    max_limit=500,
):
    """
    Convert the output of generate_dataset_catalog() into
    the catalog format expected by the existing query engine.

    Business metrics are deliberately not inferred. Only safe
    distinct-record counts are generated automatically.
    """

    if not isinstance(generated_catalog, dict):
        raise ValueError("Generated catalog must be a dictionary.")

    generated_tables = generated_catalog.get("tables")

    if not isinstance(generated_tables, dict) or not generated_tables:
        raise ValueError("Generated catalog contains no tables.")

    confirmed_primary_keys = confirmed_primary_keys or {}

    table_names = list(generated_tables.keys())
    aliases = _make_aliases(table_names)

    tables = {}
    primary_keys = {}

    # Build table definitions.
    for table_name, table_profile in generated_tables.items():
        columns_profile = table_profile.get("columns", {})

        if not columns_profile:
            raise ValueError(
                f"Table '{table_name}' has no profiled columns."
            )

        primary_key = _choose_primary_key(
            table_name,
            table_profile,
            confirmed_primary_keys,
        )

        primary_keys[table_name] = primary_key

        columns = {
            column_name: _column_type(profile)
            for column_name, profile in columns_profile.items()
        }

        semantic_profiles = {
            column_name: profile.get("semantic_profile", {})
            for column_name, profile in columns_profile.items()
        }

        tables[table_name] = {
            "description": f"Uploaded dataset table: {table_name}",
            "alias": aliases[table_name],
            "primary_key": primary_key,
            "columns": columns,
            "semantic_profiles": semantic_profiles,
        }

    # Convert detected relationships into LEFT JOIN definitions.
    joins = []
    seen_relationships = set()

    for relationship in generated_catalog.get("relationships", []):
        child_table = relationship.get("child_table")
        parent_table = relationship.get("parent_table")
        child_column = relationship.get("child_column")
        parent_column = relationship.get("parent_column")

        if child_table not in tables or parent_table not in tables:
            continue

        if child_column not in tables[child_table]["columns"]:
            continue

        if parent_column not in tables[parent_table]["columns"]:
            continue

        # Create a direction-independent relationship key.
        relationship_key = tuple(sorted([
            (child_table, child_column),
            (parent_table, parent_column)
        ]))

        # Skip relationships already added in the opposite direction.
        if relationship_key in seen_relationships:
            continue

        seen_relationships.add(relationship_key)

        joins.append({
            "name": _safe_identifier(
                f"{parent_table}_{child_table}"
            ),
            "left_table": parent_table,
            "left_column": parent_column,
            "right_table": child_table,
            "right_column": child_column,
            "type": "left",
        })

    # Choose a root table that preserves the most likely fact records.
    child_counts = {name: 0 for name in table_names}

    for join in joins:
        child_counts[join["left_table"]] += 1

    root_table = max(
        table_names,
        key=lambda name: (
            child_counts[name],
            generated_tables[name].get("row_count", 0),
        ),
    )

    metrics = {}

    for table_name, primary_key in primary_keys.items():
        metric_name = _make_unique_name(
            f"{table_name}_count",
            metrics,
        )

        metrics[metric_name] = {
            "description": (
                f"Number of distinct records in the {table_name} table"
            ),
            "aggregation": "count_distinct",
            "table": table_name,
            "column": primary_key,
        }

        # Generate aggregation metrics for every numeric column.
        columns_profile = generated_tables[table_name].get(
            "columns", {}
        )

        for column_name, profile in columns_profile.items():
            column_type = _column_type(profile)

            if column_type not in ("integer", "number"):
                continue

            for aggregation in ("sum", "avg", "min", "max"):
                metric_name = _make_unique_name(
                    f"{table_name}_{column_name}_{aggregation}",
                    metrics,
                )

                metrics[metric_name] = {
                    "description": (
                        f"{aggregation.upper()} of {column_name} "
                        f"in the {table_name} table"
                    ),
                    "aggregation": aggregation,
                    "table": table_name,
                    "column": column_name,
                }

    dimensions = {}
    filters = {}

    # Add conservative dimensions and filters.
    for table_name, table_profile in generated_tables.items():
        columns_profile = table_profile.get("columns", {})
        row_count = table_profile.get("row_count", 0)

        for column_name, profile in columns_profile.items():
            data_type = _column_type(profile)
            unique_count = profile.get("unique_count", 0)
            is_identifier = profile.get("identifier_candidate", False)

            # Date columns get standard date transformations.
            if data_type == "date":
                # Preserve the raw date as a dimension for
                # grouping by individual dates.
                dimension_name = _make_unique_name(
                    column_name,
                    dimensions,
                )

                dimensions[dimension_name] = {
                    "table": table_name,
                    "column": column_name,
                    "type": "date",
                }
                for suffix, transform in (
                    ("year", "year"),
                    ("month", "year_month"),
                    ("quarter", "quarter"),
                ):
                    dimension_name = _make_unique_name(
                        f"{column_name}_{suffix}",
                        dimensions,
                    )

                    dimensions[dimension_name] = {
                        "table": table_name,
                        "column": column_name,
                        "type": "string",
                        "transform": transform,
                    }

                continue

            # Preserve identifiers as dimensions for record-level listings.
            if is_identifier or column_name == primary_keys[table_name]:
                dimension_name = _make_unique_name(
                    column_name,
                    dimensions,
                )

                dimensions[dimension_name] = {
                    "table": table_name,
                    "column": column_name,
                    "type": data_type,
                }

                continue

            # Keep useful categorical columns in small datasets.
            if data_type == "string":
                cardinality_threshold = max(
                    10,
                    min(100, row_count * 0.5)
                )

                if unique_count > cardinality_threshold:
                    continue

                dimension_name = _make_unique_name(
                    column_name,
                    dimensions,
                )

                dimensions[dimension_name] = {
                    "table": table_name,
                    "column": column_name,
                    "type": "string",
                }

                filter_name = _make_unique_name(
                    column_name,
                    filters,
                )

                filters[filter_name] = {
                    "table": table_name,
                    "column": column_name,
                    "type": "string",
                    "operators": ["eq"],
                }

            elif data_type in ("integer", "number"):
                filter_name = _make_unique_name(
                    column_name,
                    filters,
                )

                filters[filter_name] = {
                    "table": table_name,
                    "column": column_name,
                    "type": data_type,
                    "operators": ["eq", "gt", "gte", "lt", "lte"],
                }

    # Configure a default date only when the choice is unambiguous.
    date_columns = []

    for table_name, table in tables.items():
        for column_name, data_type in table["columns"].items():
            if data_type == "date":
                date_columns.append((table_name, column_name))

    default_date_column = (
        date_columns[0][1] if len(date_columns) == 1 else None
    )
    # Build date-role metadata for planner date resolution.
    date_column_metadata = {}

    for table_name, column_name in date_columns:
        date_name = _make_unique_name(
            f"{table_name}_{column_name}",
            date_column_metadata,
        )

        keywords = [
            column_name.replace("_", " ").lower(),
        ]

        if len(date_columns) == 1:
            keywords.append("date")

        date_column_metadata[date_name] = {
            "table": table_name,
            "column": column_name,
            "keywords": list(dict.fromkeys(keywords)),
        }

    catalog = {
        "catalog_version": 1,
        "dataset_id": _safe_identifier(dataset_name),
        "dataset_name": dataset_name,
        "database": {
            "type": "sqlite",
            "file": database_file,
        },
        "tables": tables,
        "joins": joins,
        "metrics": metrics,
        "dimensions": dimensions,
        "filters": filters,
        "date_columns": date_column_metadata,
        "default_settings": {
            "max_limit": max_limit,
            "default_limit": min(100, max_limit),
            "default_date_column": default_date_column,
            "root_table": root_table,
            "read_only": True,
        },
    }

    validate_catalog(catalog)

    return catalog
