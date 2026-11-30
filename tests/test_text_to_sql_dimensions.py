import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sql.text_to_sql import (
    build_known_sql,
    dimension_values,
    has_dimension,
)


class TestCatalogDimensionHelpers(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.database_path = Path(self.temp_dir.name) / "dataset.sqlite"

    def tearDown(self):
        self.temp_dir.cleanup()

    def _create_catalog(self, dimensions):
        with sqlite3.connect(self.database_path) as connection:
            for definition in dimensions.values():
                table = definition["table"]
                column = definition["column"]
                connection.execute(f"CREATE TABLE IF NOT EXISTS {table} ({column} TEXT)")
                value_map = {
                    "branch": ["North Branch", "South Branch"],
                    "loan_type": ["Home Loan", "Auto Loan"],
                    "transport_mode": ["Air Freight", "Rail"],
                    "region": ["West Region", "East Region"],
                }
                connection.executemany(
                    f"INSERT INTO {table} ({column}) VALUES (?)",
                    [(value,) for value in value_map[definition["name"]]],
                )
        for definition in dimensions.values():
            definition.pop("name", None)
        return {
            "dataset_id": "custom",
            "database": {"type": "sqlite", "file": str(self.database_path)},
            "tables": {
                definition["table"]: {"columns": {definition["column"]: "string"}}
                for definition in dimensions.values()
            },
            "dimensions": dimensions,
        }

    def test_banking_dimensions_read_catalog_values(self):
        dimensions = {
            "branch": {"name": "branch", "table": "branches", "column": "branch"},
            "loan_type": {"name": "loan_type", "table": "loans", "column": "loan_type"},
        }
        catalog = self._create_catalog(dimensions)

        self.assertEqual(dimension_values("branch", catalog=catalog), ["north branch", "south branch"])
        self.assertEqual(dimension_values("loan_type", catalog=catalog), ["auto loan", "home loan"])
        self.assertTrue(has_dimension("Show loans for Home Loan", "loan_type", catalog=catalog))
        self.assertTrue(has_dimension("Show balances by branch", "branch", catalog=catalog))

    def test_logistics_dimensions_read_catalog_values(self):
        dimensions = {
            "transport_mode": {"name": "transport_mode", "table": "shipments", "column": "transport_mode"},
            "region": {"name": "region", "table": "shipping_regions", "column": "region"},
        }
        catalog = self._create_catalog(dimensions)

        self.assertEqual(
            dimension_values("transport_mode", catalog=catalog),
            ["air freight", "rail"],
        )
        self.assertEqual(
            dimension_values("region", catalog=catalog),
            ["east region", "west region"],
        )
        self.assertTrue(has_dimension("Ship by Air Freight", "transport_mode", catalog=catalog))
        self.assertTrue(has_dimension("Shipments by region", "region", catalog=catalog))

    def test_retail_dimension_defaults_remain_supported(self):
        for dimension in ("city", "category", "segment"):
            with self.subTest(dimension=dimension):
                values = dimension_values(dimension)
                self.assertTrue(values)
                self.assertTrue(has_dimension(f"Show results for {values[0]}", dimension))

    @patch("sql.text_to_sql.dimension_values")
    def test_non_retail_catalog_never_reads_default_dimension_values(self, mock_values):
        catalog = {
            "database": {"file": str(self.database_path)},
            "tables": {"branches": {"columns": {"branch": "string"}}},
            "dimensions": {"branch": {"table": "branches", "column": "branch"}},
        }

        self.assertIsNone(build_known_sql("Show revenue by branch", catalog=catalog))
        mock_values.assert_not_called()

    def test_temporal_dimension_detection_is_preserved(self):
        self.assertTrue(has_dimension("Show revenue by month", "month"))
        self.assertTrue(has_dimension("Compare annual revenue", "year"))
        self.assertTrue(has_dimension("Show revenue for Q2", "quarter"))

        catalog = {
            "dimensions": {
                "month": {"transform": "year_month"},
                "fiscal_year": {"transform": "year"},
                "quarter": {"transform": "quarter"},
            },
        }
        self.assertTrue(has_dimension("Revenue monthly", "month", catalog=catalog))
        self.assertTrue(has_dimension("Revenue in 2025", "fiscal_year", catalog=catalog))
        self.assertTrue(has_dimension("Revenue quarterly", "quarter", catalog=catalog))


if __name__ == "__main__":
    unittest.main()
