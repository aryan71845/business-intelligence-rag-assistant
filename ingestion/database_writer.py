
"""Write uploaded DataFrames into an isolated SQLite database."""

import re
import sqlite3
from pathlib import Path

import pandas as pd


def write_dataset_database(dataframes, database_path):
    """
    Save uploaded DataFrames as tables in a new SQLite database.

    Existing database files are never overwritten.
    Returns the absolute path to the created database.
    """

    if not isinstance(dataframes, dict) or not dataframes:
        raise ValueError("At least one dataset table is required.")

    validated_tables = {}
    seen_names = set()

    # Validate all inputs before creating the database.
    for table_name, dataframe in dataframes.items():
        if not isinstance(table_name, str) or not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]*", table_name
        ):
            raise ValueError(f"Invalid table name: {table_name}")

        normalised_name = table_name.lower()

        if normalised_name in seen_names:
            raise ValueError(
                f"Duplicate table name: {table_name}"
            )

        seen_names.add(normalised_name)

        if not isinstance(dataframe, pd.DataFrame):
            raise ValueError(
                f"Table '{table_name}' must contain a pandas DataFrame."
            )

        if dataframe.empty:
            raise ValueError(
                f"Table '{table_name}' contains no rows."
            )

        if len(dataframe.columns) == 0:
            raise ValueError(
                f"Table '{table_name}' contains no columns."
            )

        if not dataframe.columns.is_unique:
            raise ValueError(
                f"Table '{table_name}' contains duplicate column names."
            )

        validated_tables[table_name] = dataframe

    path = Path(database_path).expanduser().resolve()

    if path.suffix.lower() != ".db":
        raise ValueError("Database path must use the .db extension.")

    if path.exists():
        raise FileExistsError(
            f"Database already exists and will not be overwritten: {path}"
        )

    path.parent.mkdir(parents=True, exist_ok=True)

    connection = None

    try:
        connection = sqlite3.connect(str(path))

        for table_name, dataframe in validated_tables.items():
            dataframe.to_sql(
                table_name,
                connection,
                if_exists="fail",
                index=False,
            )

        connection.commit()

    except Exception:
        if connection is not None:
            connection.rollback()
            connection.close()
            connection = None

        if path.exists():
            path.unlink()

        raise

    finally:
        if connection is not None:
            connection.close()

    return str(path)
