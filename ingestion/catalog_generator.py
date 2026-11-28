
import re

from ingestion.schema_profiler import profile_dataframe
from ingestion.relationship_detector import detect_relationships


def _make_description(table_name):
    """Generate a basic human-readable table description."""
    name = re.sub(r"[_\-]+", " ", str(table_name))
    name = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)
    return f"Dataset containing {name.lower()} information."


def _make_column_description(column_name, data_type):
    """Generate a basic column description."""
    name = re.sub(r"[_\-]+", " ", str(column_name))
    name = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)

    return f"{name.lower()} ({data_type})."


def generate_dataset_catalog(dataframes, sample_size=5):
    """
    Generate a structured catalog for multiple uploaded datasets.

    dataframes: dictionary mapping table names to pandas DataFrames.
    """

    if not isinstance(dataframes, dict) or not dataframes:
        raise ValueError("dataframes must be a non-empty dictionary.")

    if not isinstance(sample_size, int) or isinstance(sample_size, bool):
        raise ValueError("sample_size must be a positive integer.")

    if sample_size <= 0:
        raise ValueError("sample_size must be a positive integer.")

    tables = {}

    for table_name, dataframe in dataframes.items():
        if not isinstance(table_name, str) or not table_name.strip():
            raise ValueError("Every table must have a valid string name.")

        profile = profile_dataframe(
            dataframe,
            sample_size=sample_size
        )

        columns = {}

        for column in profile["columns"]:
            columns[column["name"]] = {
                "data_type": column["data_type"],
                "description": _make_column_description(
                    column["name"],
                    column["data_type"]
                ),
                "missing_count": column["missing_count"],
                "missing_percentage": column["missing_percentage"],
                "unique_count": column["unique_count"],
                "identifier_candidate": column["identifier_candidate"],
                "primary_key_candidate": column["primary_key_candidate"],
                "sample_values": column["sample_values"],
                "semantic_profile": column["semantic_profile"]
            }

        tables[table_name] = {
            "description": _make_description(table_name),
            "row_count": profile["row_count"],
            "column_count": profile["column_count"],
            "duplicate_row_count": profile["duplicate_row_count"],
            "primary_key_candidates": profile["primary_key_candidates"],
            "columns": columns
        }

    relationships = []

    if len(dataframes) >= 2:
        relationships = detect_relationships(dataframes)

    return {
        "catalog_version": 1,
        "table_count": len(tables),
        "tables": tables,
        "relationships": relationships
    }
