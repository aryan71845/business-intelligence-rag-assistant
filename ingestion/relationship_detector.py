
import re
import pandas as pd


def _normalise_column_name(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _is_identifier(name):
    """
    Identify plausible relationship-key column names.

    Supports conventional and generic identifier names while
    excluding common descriptive and time-based dimensions.
    """
    normalised = _normalise_column_name(name)

    if not normalised:
        return False

    excluded_names = {
        "year",
        "month",
        "day",
        "quarter",
        "week",
        "date",
        "datetime",
        "timestamp",
        "city",
        "country",
        "state",
        "region",
        "category",
        "type",
        "status",
        "gender",
        "department",
        "segment",
    }

    if normalised in excluded_names:
        return False

    identifier_suffixes = (
        "id",
        "key",
        "identifier",
        "code",
        "ref",
        "reference",
        "number",
        "no",
    )

    return normalised.endswith(identifier_suffixes)


def _compatible_values(child_series, parent_series):
    child_values = set(child_series.dropna().astype(str))
    parent_values = set(parent_series.dropna().astype(str))

    if not child_values or not parent_values:
        return 0.0

    return len(child_values & parent_values) / len(child_values)


def detect_relationships(dataframes, min_match_rate=0.8):
    """
    Detect likely many-to-one relationships between DataFrames.

    dataframes: dictionary of table names and pandas DataFrames.
    min_match_rate: minimum proportion of child values found in parent.
    """

    if not isinstance(dataframes, dict) or len(dataframes) < 2:
        raise ValueError("At least two DataFrames are required.")

    if not isinstance(min_match_rate, (int, float)) or isinstance(
        min_match_rate, bool
    ) or not 0 < min_match_rate <= 1:
        raise ValueError("min_match_rate must be between 0 and 1.")

    for table_name, dataframe in dataframes.items():
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError(f"{table_name} must be a pandas DataFrame.")

    relationships = []

    table_names = list(dataframes.keys())

    for child_table in table_names:
        child_df = dataframes[child_table]

        for parent_table in table_names:
            if child_table == parent_table:
                continue

            parent_df = dataframes[parent_table]

            for child_column in child_df.columns:
                if not _is_identifier(child_column):
                    continue

                for parent_column in parent_df.columns:
                    if (
                        _normalise_column_name(child_column)
                        != _normalise_column_name(parent_column)
                    ):
                        continue

                    parent_values = parent_df[parent_column].dropna()

                    if parent_values.empty:
                        continue

                    # A referenced key should be unique in the parent.
                    if parent_values.astype(str).duplicated().any():
                        continue

                    match_rate = _compatible_values(
                        child_df[child_column],
                        parent_df[parent_column]
                    )

                    if match_rate < min_match_rate:
                        continue

                    child_values = child_df[child_column].dropna().astype(str)

                    if child_values.empty:
                        continue

                    child_is_unique = not child_values.duplicated().any()

                    relationship_type = (
                        "one-to-one"
                        if child_is_unique
                        else "many-to-one"
                    )

                    relationships.append({
                        "child_table": child_table,
                        "child_column": child_column,
                        "parent_table": parent_table,
                        "parent_column": parent_column,
                        "relationship": relationship_type,
                        "match_rate": round(match_rate, 4)
                    })

    return relationships
