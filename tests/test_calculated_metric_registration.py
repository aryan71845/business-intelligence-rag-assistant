import unittest

from ingestion.calculated_metrics import (
    add_calculated_metric,
    approve_calculated_metric,
)
from catalog.catalog_loader import validate_catalog
from sql.query_plan import _metric_semantics_are_valid

def make_catalog():
    approved_measure = {
        "role": "measure",
        "field_approval": {"role": "approved"},
    }

    return {
        "catalog_version": 1,
        "dataset_id": "test_dataset",
        "dataset_name": "Test Dataset",
        "database": {
            "type": "sqlite",
            "file": "test.db",
        },
        "tables": {
            "transactions": {
                "description": "Test transactions",
                "alias": "t1",
                "primary_key": "transaction_id",
                "columns": {
                    "transaction_id": "string",
                    "revenue": "number",
                    "cost": "number",
                    "units": "integer",
                    "region": "string",
                },
                "semantic_profiles": {
                    "revenue": approved_measure,
                    "cost": approved_measure,
                    "units": approved_measure,
                },
            }
        },
        "joins": [],
        "metrics": {
            "revenue_sum": {
                "aggregation": "sum",
                "table": "transactions",
                "column": "revenue",
            }
        },
        "dimensions": {},
        "filters": {},
        "default_settings": {
            "root_table": "transactions",
            "max_limit": 500,
            "default_limit": 100,
        },
    }


class TestCalculatedMetricRegistration(unittest.TestCase):

    def test_registers_calculated_metric(self):
        catalog = make_catalog()

        add_calculated_metric(
            catalog,
            "profit",
            "transactions",
            "revenue - cost",
            "sum",
        )

        self.assertIn("profit", catalog["metrics"])
        self.assertEqual(
            catalog["metrics"]["profit"]["calculation"],
            "expression",
        )

    def test_metric_starts_pending(self):
        catalog = make_catalog()

        add_calculated_metric(
            catalog, "profit", "transactions",
            "revenue - cost", "sum"
        )

        self.assertEqual(
            catalog["metrics"]["profit"]["approval_status"],
            "pending",
        )
    def test_planner_rejects_pending_metric_and_accepts_approved_metric(self):
        catalog = make_catalog()

        add_calculated_metric(
            catalog,
            "profit",
            "transactions",
            "revenue - cost",
            "sum",
        )

        # Pending calculated metrics must not be planner-valid.
        self.assertFalse(
            _metric_semantics_are_valid("profit", catalog)
        )

        # Approval should make the metric planner-valid.
        approve_calculated_metric(catalog, "profit")

        self.assertTrue(
            _metric_semantics_are_valid("profit", catalog)
        )
    def test_saves_expression_columns_and_aggregation(self):
        catalog = make_catalog()

        add_calculated_metric(
            catalog, "profit", "transactions",
            "revenue - cost", "sum"
        )

        metric = catalog["metrics"]["profit"]

        self.assertEqual(metric["expression"], "revenue - cost")
        self.assertEqual(metric["columns"], ["revenue", "cost"])
        self.assertEqual(metric["aggregation"], "sum")
        self.assertEqual(metric["table"], "transactions")

    def test_rejects_duplicate_metric_name(self):
        catalog = make_catalog()

        with self.assertRaises(ValueError):
            add_calculated_metric(
                catalog, "revenue_sum", "transactions",
                "revenue - cost", "sum"
            )

    def test_rejects_invalid_aggregation(self):
        catalog = make_catalog()

        with self.assertRaises(ValueError):
            add_calculated_metric(
                catalog, "profit", "transactions",
                "revenue - cost", "count"
            )

    def test_rejects_unapproved_column(self):
        catalog = make_catalog()

        with self.assertRaises(ValueError):
            add_calculated_metric(
                catalog, "invalid_metric", "transactions",
                "revenue - region", "sum"
            )
    def test_registered_metric_passes_catalog_validation(self):
        catalog = make_catalog()

        add_calculated_metric(
            catalog, "profit", "transactions",
            "revenue - cost", "sum"
        )

        self.assertTrue(validate_catalog(catalog))

    def test_pending_metric_is_valid_but_not_executable_yet(self):
        catalog = make_catalog()

        add_calculated_metric(
            catalog, "profit", "transactions",
            "revenue - cost", "sum"
        )

        self.assertEqual(
            catalog["metrics"]["profit"]["approval_status"],
            "pending",
        )
        self.assertTrue(validate_catalog(catalog))

    def test_catalog_rejects_mismatched_expression_columns(self):
        catalog = make_catalog()

        add_calculated_metric(
            catalog, "profit", "transactions",
            "revenue - cost", "sum"
        )

        catalog["metrics"]["profit"]["columns"] = ["revenue"]

        with self.assertRaises(ValueError):
            validate_catalog(catalog)

if __name__ == "__main__":
    unittest.main()