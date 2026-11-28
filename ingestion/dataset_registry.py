
"""Persistent registry for uploaded custom datasets."""

import json
import os
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIRECTORY = PROJECT_ROOT / "data" / "uploaded_datasets"
REGISTRY_PATH = DATASET_DIRECTORY / "registry.json"


def _load_registry():
    """Load registered datasets from disk."""
    if not REGISTRY_PATH.exists():
        return {"datasets": []}

    with REGISTRY_PATH.open("r", encoding="utf-8") as file:
        registry = json.load(file)

    if not isinstance(registry, dict) or not isinstance(
        registry.get("datasets"), list
    ):
        raise ValueError("Dataset registry has an invalid format.")

    return registry


def _save_registry(registry):
    """Atomically save registry metadata."""
    DATASET_DIRECTORY.mkdir(parents=True, exist_ok=True)

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=DATASET_DIRECTORY,
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
            json.dump(registry, file, indent=4)

        os.replace(temporary_path, REGISTRY_PATH)

    finally:
        if temporary_path and temporary_path.exists():
            temporary_path.unlink()


def register_dataset(
    dataset_id,
    name,
    database_path,
    tables,
    catalog=None,
):
    """Register a successfully created custom dataset."""

    if not isinstance(dataset_id, str) or not re.fullmatch(
        r"[A-Za-z0-9_-]+", dataset_id
    ):
        raise ValueError("Invalid dataset ID.")

    if not isinstance(name, str) or not name.strip():
        raise ValueError("Dataset name is required.")

    if not isinstance(tables, list) or not tables:
        raise ValueError("At least one table is required.")

    database = Path(database_path).resolve()
    managed_directory = DATASET_DIRECTORY.resolve()

    if (
        database.parent != managed_directory
        or not database.name.startswith("dataset_")
        or database.suffix.lower() != ".db"
        or not database.is_file()
    ):
        raise ValueError("Database is not a valid managed dataset file.")

    registry = _load_registry()

    if any(
        item["dataset_id"] == dataset_id
        for item in registry["datasets"]
    ):
        raise ValueError("Dataset ID is already registered.")

    if catalog is not None:
        if not isinstance(catalog, dict):
            raise ValueError("Catalog must be a dictionary.")

        try:
            json.dumps(catalog)
        except (TypeError, ValueError) as error:
            raise ValueError("Catalog must contain JSON-serializable data.") from error

    record = {
        "dataset_id": dataset_id,
        "name": name.strip(),
        "database_path": str(database),
        "tables": tables,
        "catalog": catalog,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    registry["datasets"].append(record)
    _save_registry(registry)

    return record


def list_datasets():
    """Return all registered datasets."""
    return _load_registry()["datasets"]


def get_dataset(dataset_id):
    """Find a dataset by its ID."""
    for dataset in list_datasets():
        if dataset["dataset_id"] == dataset_id:
            return dataset

    return None

def update_dataset_catalog(dataset_id, catalog):
    """Update and persist the catalog for a registered dataset."""

    if not isinstance(catalog, dict):
        raise ValueError("Catalog must be a dictionary.")

    try:
        json.dumps(catalog)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Catalog must contain JSON-serializable data."
        ) from error

    registry = _load_registry()

    for dataset in registry["datasets"]:
        if dataset["dataset_id"] == dataset_id:
            dataset["catalog"] = catalog
            _save_registry(registry)
            return dataset

    raise ValueError("Dataset was not found.")
def remove_dataset_record(dataset_id):
    """Remove registry metadata without deleting the database file."""
    registry = _load_registry()

    updated = [
        item
        for item in registry["datasets"]
        if item["dataset_id"] != dataset_id
    ]

    if len(updated) == len(registry["datasets"]):
        raise ValueError("Dataset was not found.")

    registry["datasets"] = updated
    _save_registry(registry)


def delete_dataset(dataset_id):
    """
    Safely delete a managed dataset database and its registry record.

    The database is temporarily moved before the registry is updated.
    If saving the registry fails, the database is restored.
    """
    registry = _load_registry()

    matches = [
        item
        for item in registry["datasets"]
        if item.get("dataset_id") == dataset_id
    ]

    if len(matches) != 1:
        raise ValueError("Dataset was not found or has duplicate records.")

    record = matches[0]

    database = Path(
        record.get("database_path", "")
    ).resolve()

    managed_directory = DATASET_DIRECTORY.resolve()

    if (
        database.parent != managed_directory
        or not database.name.startswith("dataset_")
        or database.suffix.lower() != ".db"
    ):
        raise ValueError(
            "Refusing to delete a database outside the managed dataset directory."
        )

    if not database.is_file():
        raise FileNotFoundError(
            "The dataset database does not exist."
        )

    tombstone = managed_directory / (
        f".{database.name}.{uuid.uuid4().hex}.deleting"
    )

    updated = [
        item
        for item in registry["datasets"]
        if item.get("dataset_id") != dataset_id
    ]

    # Temporarily move the database before changing registry metadata.
    os.replace(database, tombstone)

    try:
        registry["datasets"] = updated
        _save_registry(registry)

    except Exception:
        # Restore the database if registry saving fails.
        os.replace(tombstone, database)
        raise

    # Registry update succeeded; remove the temporary database file.
    try:
        tombstone.unlink()
    except OSError:
        # The registry no longer references this database.
        # A leftover temporary file can be cleaned up separately.
        pass

    return record

