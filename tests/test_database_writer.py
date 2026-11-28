
import sqlite3
import tempfile
import unittest
from pathlib import Path
from contextlib import closing
import pandas as pd

from ingestion.database_writer import write_dataset_database


class TestDatabaseWriter(unittest.TestCase):

    def test_writes_multiple_tables(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "uploaded.db"

            dataframes = {
                "branches": pd.DataFrame({
                    "branch_code": ["B01", "B02"],
                    "city": ["Delhi", "Jaipur"],
                }),
                "loans": pd.DataFrame({
                    "loan_ref": ["L001", "L002"],
                    "branch_code": ["B01", "B02"],
                }),
            }

            result = write_dataset_database(
                dataframes,
                database_path,
            )

            self.assertTrue(Path(result).is_file())

            with closing(sqlite3.connect(result)) as connection:
                tables = {
                    row[0]
                    for row in connection.execute(
                        "SELECT name FROM sqlite_master "
                        "WHERE type = 'table'"
                    )
                }

                self.assertEqual(tables, {"branches", "loans"})

                rows = connection.execute(
                    "SELECT COUNT(*) FROM loans"
                ).fetchone()[0]

                self.assertEqual(rows, 2)

    def test_returns_absolute_database_path(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result = write_dataset_database(
                {
                    "records": pd.DataFrame({"value": [1, 2]})
                },
                Path(temp_dir) / "records.db",
            )

            self.assertTrue(Path(result).is_absolute())

    def test_rejects_empty_dataset_collection(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(ValueError):
                write_dataset_database(
                    {},
                    Path(temp_dir) / "empty.db",
                )

    def test_rejects_invalid_table_name(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(ValueError):
                write_dataset_database(
                    {
                        "invalid table": pd.DataFrame({"value": [1]})
                    },
                    Path(temp_dir) / "invalid.db",
                )

    def test_does_not_overwrite_existing_database(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            database_path = Path(temp_dir) / "existing.db"
            database_path.write_bytes(b"existing database")

            with self.assertRaises(FileExistsError):
                write_dataset_database(
                    {
                        "records": pd.DataFrame({"value": [1]})
                    },
                    database_path,
                )

            self.assertEqual(
                database_path.read_bytes(),
                b"existing database",
            )

    def test_rejects_empty_dataframe(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(ValueError):
                write_dataset_database(
                    {
                        "records": pd.DataFrame(columns=["value"])
                    },
                    Path(temp_dir) / "empty.db",
                )


if __name__ == "__main__":
    unittest.main()
