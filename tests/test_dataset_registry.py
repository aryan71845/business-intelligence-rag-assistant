
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ingestion.dataset_registry import (
    register_dataset,
    list_datasets,
    get_dataset,
    remove_dataset_record,
    update_dataset_catalog,
    delete_dataset,
)


class TestDatasetRegistry(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp_dir.name) / "uploaded_datasets"
        self.directory.mkdir()

        self.database = self.directory / "dataset_test123.db"
        self.database.write_bytes(b"test database")

        self.registry_file = self.directory / "registry.json"

        self.directory_patch = patch(
            "ingestion.dataset_registry.DATASET_DIRECTORY",
            self.directory,
        )
        self.registry_patch = patch(
            "ingestion.dataset_registry.REGISTRY_PATH",
            self.registry_file,
        )

        self.directory_patch.start()
        self.registry_patch.start()

        self.addCleanup(self.directory_patch.stop)
        self.addCleanup(self.registry_patch.stop)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_registers_dataset(self):
        record = register_dataset(
            "test123",
            "Test Dataset",
            self.database,
            ["branches", "loans"],
        )

        self.assertEqual(record["name"], "Test Dataset")
        self.assertEqual(len(list_datasets()), 1)

    def test_gets_dataset_by_id(self):
        register_dataset(
            "test123",
            "Test Dataset",
            self.database,
            ["branches", "loans"],
        )

        record = get_dataset("test123")

        self.assertIsNotNone(record)
        self.assertEqual(record["dataset_id"], "test123")

    def test_returns_none_for_unknown_dataset(self):
        self.assertIsNone(get_dataset("missing"))

    def test_rejects_duplicate_dataset_id(self):
        register_dataset(
            "test123",
            "Test Dataset",
            self.database,
            ["branches"],
        )

        with self.assertRaises(ValueError):
            register_dataset(
                "test123",
                "Another Dataset",
                self.database,
                ["loans"],
            )

    def test_rejects_invalid_dataset_id(self):
        with self.assertRaises(ValueError):
            register_dataset(
                "../invalid",
                "Test Dataset",
                self.database,
                ["branches"],
            )

    def test_rejects_missing_database(self):
        with self.assertRaises(ValueError):
            register_dataset(
                "test456",
                "Missing Dataset",
                self.directory / "dataset_missing.db",
                ["branches"],
            )

    def test_removes_record_without_deleting_database(self):
        register_dataset(
            "test123",
            "Test Dataset",
            self.database,
            ["branches"],
        )

        remove_dataset_record("test123")

        self.assertEqual(list_datasets(), [])
        self.assertTrue(self.database.exists())
    
    def test_deletes_dataset_database_and_registry_record(self):
        register_dataset(
            "test123",
            "Test Dataset",
            self.database,
            ["branches"],
        )

        deleted = delete_dataset("test123")

        self.assertEqual(deleted["dataset_id"], "test123")
        self.assertFalse(self.database.exists())
        self.assertEqual(list_datasets(), [])

    def test_delete_rejects_unknown_dataset(self):
        with self.assertRaises(ValueError):
            delete_dataset("missing")

        self.assertTrue(self.database.exists())

    def test_delete_rejects_database_outside_managed_directory(self):
        register_dataset(
            "test123",
            "Test Dataset",
            self.database,
            ["branches"],
        )

        registry = {
            "datasets": list_datasets()
        }
        registry["datasets"][0]["database_path"] = str(
            self.directory.parent / "outside.db"
        )

        with self.registry_file.open("w", encoding="utf-8") as file:
            json.dump(registry, file)

        with self.assertRaises(ValueError):
            delete_dataset("test123")

        self.assertTrue(self.database.exists())

    def test_restores_database_if_registry_save_fails(self):
        register_dataset(
            "test123",
            "Test Dataset",
            self.database,
            ["branches"],
        )

        with patch(
            "ingestion.dataset_registry._save_registry",
            side_effect=OSError("Simulated registry write failure"),
        ):
            with self.assertRaises(OSError):
                delete_dataset("test123")

        self.assertTrue(self.database.exists())
        self.assertIsNotNone(get_dataset("test123"))

    def test_catalog_is_persisted(self):
        catalog = {
            "tables": {
                "branches": {
                    "columns": ["branch_code", "municipality"]
                }
            }
        }

        register_dataset(
            "test123",
            "Test Dataset",
            self.database,
            ["branches"],
            catalog=catalog,
        )

        saved_dataset = get_dataset("test123")

        self.assertEqual(saved_dataset["catalog"], catalog)

    def test_registry_persists_records(self):
        register_dataset(
            "test123",
            "Test Dataset",
            self.database,
            ["branches"],
        )

        with self.registry_file.open(encoding="utf-8") as file:
            saved = json.load(file)

        self.assertEqual(saved["datasets"][0]["dataset_id"], "test123")
    def test_updates_and_persists_dataset_catalog(self):
        original_catalog = {"tables": {"branches": {}}}

        register_dataset(
            "test123",
            "Test Dataset",
            self.database,
            ["branches"],
            catalog=original_catalog,
        )

        updated_catalog = {
            "tables": {
                "branches": {
                    "semantic_profiles": {
                        "municipality": {
                            "role": "dimension",
                            "field_approval": {
                                "role": "approved"
                            },
                        }
                    }
                }
            }
        }

        update_dataset_catalog("test123", updated_catalog)

        saved_dataset = get_dataset("test123")

        self.assertEqual(
            saved_dataset["catalog"],
            updated_catalog,
        )

    def test_rejects_unknown_dataset_catalog_update(self):
        with self.assertRaises(ValueError):
            update_dataset_catalog(
                "missing",
                {"tables": {}},
            )

    def test_rejects_non_dictionary_catalog_update(self):
        register_dataset(
            "test123",
            "Test Dataset",
            self.database,
            ["branches"],
        )

        with self.assertRaises(ValueError):
            update_dataset_catalog("test123", [])

if __name__ == "__main__":
    unittest.main()
