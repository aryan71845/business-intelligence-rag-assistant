
import re

import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_float_dtype,
    is_integer_dtype,
    is_numeric_dtype,
)


def _has_identifier_name(column_name):
    """Check whether a column name suggests an identifier."""

    name = re.sub(r"[^a-z0-9]+", "_", str(column_name).lower())
    return bool(
        re.search(r"(?:^|_)(?:id|key|identifier)$", name)
    )
def _has_identifier_values(series):
    """Check whether text values resemble structured identifiers."""

    values = series.dropna().astype(str).str.strip()

    if values.empty:
        return False

    identifier_pattern = r"^(?=.*[A-Za-z])(?=.*\d)[A-Za-z0-9_-]+$"

    return bool(
        values.str.match(identifier_pattern).mean() >= 0.8
    )
def _infer_semantic_profile(
    column_name,
    data_type,
    identifier_candidate,
    series,
):
    """Generate cautious, unapproved semantic suggestions for a column."""

    name = re.sub(
        r"[^a-z0-9]+",
        "_",
        str(column_name).lower()
    )

    tokens = set(name.split("_"))

    if data_type == "datetime":
        role = "date"
        role_confidence = 0.99

    elif identifier_candidate:
        role = "id"
        role_confidence = 0.95

    elif data_type in ("integer", "float", "numeric"):
        role = "measure"
        role_confidence = 0.90

    else:
        role = "dimension"
        role_confidence = 0.85

    default_aggregation = None
    aggregation_confidence = 0.0

    if role == "measure":
        average_terms = {
            "price", "rate", "percentage", "percent",
            "ratio", "score", "rating", "salary",
            "age", "duration",
        }

        sum_terms = {
            "quantity", "units", "revenue", "sales",
            "amount", "cost", "expense", "profit",
            "volume",
        }

        if tokens & average_terms:
            default_aggregation = "avg"
            aggregation_confidence = 0.65

        elif tokens & sum_terms:
            default_aggregation = "sum"
            aggregation_confidence = 0.65

    percentage_scale = None
    percentage_confidence = 0.0

    percentage_terms = {
        "percentage", "percent", "pct", "rate"
    }

    if role == "measure" and tokens & percentage_terms:
        numeric_values = pd.to_numeric(
            series,
            errors="coerce"
        ).dropna()

        if not numeric_values.empty:
            minimum = float(numeric_values.min())
            maximum = float(numeric_values.max())

            if minimum >= 0 and maximum <= 1:
                percentage_scale = "0_to_1"
                percentage_confidence = 0.60

            elif minimum >= 0 and maximum <= 100:
                percentage_scale = "0_to_100"
                percentage_confidence = 0.60

    confidence = role_confidence

    if aggregation_confidence:
        confidence = min(confidence, aggregation_confidence)

    if percentage_confidence:
        confidence = min(confidence, percentage_confidence)

    return {
        "role": role,
        "default_aggregation": default_aggregation,
        "unit": None,
        "percentage_scale": percentage_scale,
        "better_direction": None,
        "confidence": round(confidence, 2),
        "approval_status": "pending",
        "field_approval": {
            "role": "pending",
            "default_aggregation": "pending",
            "unit": "pending",
            "percentage_scale": "pending",
            "better_direction": "pending",
        },
    }


def _infer_data_type(series, column_name):
    if _has_identifier_name(column_name):
        return "text"
    """Infer a practical data type from a pandas Series."""
    if is_bool_dtype(series):
        return "boolean"

    if is_datetime64_any_dtype(series):
        return "datetime"

    if is_integer_dtype(series):
        return "integer"

    if is_float_dtype(series):
        return "float"

    if is_numeric_dtype(series):
        return "numeric"

    values = series.dropna().astype(str).str.strip()

    if values.empty:
        return "unknown"

    # Preserve numeric-looking identifiers as text.
    if _has_identifier_name(column_name):
        return "text"

    normalized = set(values.str.lower().unique())

    if normalized.issubset({"true", "false", "yes", "no", "y", "n"}):
        return "boolean"

    numeric_values = pd.to_numeric(values, errors="coerce")

    if numeric_values.notna().all():
        if (numeric_values % 1 == 0).all():
            return "integer"
        return "float"

    # Attempt date detection only when values contain date-like separators.
    if values.str.contains(r"[-/:T]", regex=True).mean() >= 0.8:
        parsed_dates = pd.to_datetime(values, errors="coerce")
        if parsed_dates.notna().mean() >= 0.8:
            return "datetime"

    return "text"


def _make_json_safe(value):
    """Convert pandas and NumPy values into serializable Python values."""

    if pd.isna(value):
        return None

    if hasattr(value, "isoformat"):
        return value.isoformat()

    if hasattr(value, "item"):
        return value.item()

    return value


def profile_dataframe(dataframe, sample_size=5):
    """
    Inspect a DataFrame and return its schema and data-quality profile.

    This function does not modify the input DataFrame or any database.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if isinstance(sample_size, bool) or not isinstance(sample_size, int):
        raise ValueError("sample_size must be a positive integer.")

    if sample_size < 1:
        raise ValueError("sample_size must be a positive integer.")

    if dataframe.empty:
        raise ValueError("The dataset has no data rows or columns.")

    if len(dataframe.columns) != len(set(dataframe.columns)):
        raise ValueError("Duplicate column names are not supported.")

    columns = []
    primary_key_candidates = []

    for column_name in dataframe.columns:
        series = dataframe[column_name]

        row_count = len(series)
        missing_count = int(series.isna().sum())
        non_missing_count = row_count - missing_count
        unique_count = int(series.nunique(dropna=True))

        data_type = _infer_data_type(series, column_name)
        identifier_name = _has_identifier_name(column_name)

        value_looks_like_identifier = (
            data_type == "text"
            and _has_identifier_values(series)
        )

        identifier_candidate = (
            data_type != "datetime"
            and (
                identifier_name
                or value_looks_like_identifier
            )
        )

        primary_key_candidate = (
            data_type != "datetime"
            and non_missing_count == row_count
            and unique_count == row_count
            and identifier_candidate
        )

        if primary_key_candidate:
            primary_key_candidates.append(column_name)

        sample_values = [
            _make_json_safe(value)
            for value in (
                series.dropna()
                .drop_duplicates()
                .head(sample_size)
                .tolist()
            )
        ]

        semantic_profile = _infer_semantic_profile(
            column_name=column_name,
            data_type=data_type,
            identifier_candidate=identifier_candidate,
            series=series,
        )

        columns.append({
            "name": str(column_name),
            "data_type": data_type,
            "missing_count": missing_count,
            "missing_percentage": round(
                (missing_count / row_count) * 100, 2
            ),
            "unique_count": unique_count,
            "identifier_candidate": identifier_candidate,
            "primary_key_candidate": primary_key_candidate,
            "sample_values": sample_values,
            "semantic_profile": semantic_profile,
        })

    return {
        "row_count": int(len(dataframe)),
        "column_count": int(len(dataframe.columns)),
        "duplicate_row_count": int(dataframe.duplicated().sum()),
        "primary_key_candidates": primary_key_candidates,
        "columns": columns,
    }


def profile_csv(source, sample_size=5):
    """
    Read and profile a CSV file or file-like object.

    The original position of a seekable file object is restored.
    """

    original_position = None

    if hasattr(source, "tell") and hasattr(source, "seek"):
        try:
            original_position = source.tell()
            source.seek(0)
        except (OSError, ValueError):
            original_position = None

    try:
        dataframe = pd.read_csv(source)
        return profile_dataframe(dataframe, sample_size=sample_size)
    finally:
        if original_position is not None:
            source.seek(original_position)
