
from pathlib import Path
import re

import pandas as pd


SUPPORTED_EXTENSIONS = {".csv", ".xlsx"}


def _make_table_name(filename):
    """Convert a filename into a clean table name."""
    name = Path(filename).stem.strip().lower()
    name = re.sub(r"[^a-z0-9_]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")

    if not name:
        raise ValueError("Filename must produce a valid table name.")

    if name[0].isdigit():
        name = f"table_{name}"

    return name


def load_uploaded_files(uploaded_files):
    """
    Load multiple uploaded CSV or Excel files into DataFrames.

    Accepts file-like objects with a name attribute.
    Returns a dictionary mapping table names to DataFrames.
    """

    if not uploaded_files:
        raise ValueError("At least one file must be provided.")

    datasets = {}

    for uploaded_file in uploaded_files:
        filename = getattr(uploaded_file, "name", None)

        if not isinstance(filename, str) or not filename.strip():
            raise ValueError("Every uploaded file must have a valid filename.")

        extension = Path(filename).suffix.lower()

        if extension not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file format: {extension}. "
                "Only CSV and XLSX files are supported."
            )

        table_name = _make_table_name(filename)

        if table_name in datasets:
            raise ValueError(
                f"Duplicate table name detected: {table_name}"
            )

        try:
            if extension == ".csv":
                dataframe = pd.read_csv(uploaded_file)
            else:
                dataframe = pd.read_excel(uploaded_file, engine="openpyxl")

        except Exception as exc:
            raise ValueError(
                f"Could not read {filename}: {exc}"
            ) from exc

        if dataframe.empty:
            raise ValueError(f"{filename} contains no data.")

        if len(dataframe.columns) == 0:
            raise ValueError(f"{filename} contains no columns.")

        datasets[table_name] = dataframe

    return datasets
