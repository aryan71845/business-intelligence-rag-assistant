import unittest

from sql.query_plan import validate_query_plan


class TestQueryPlanValidation(unittest.TestCase):

    def test_grouping_by_segment_rejects_invented_filter(self):
        question = "Show refunded orders by customer segment in 2025."

        plan = {
            "metrics": ["refunded_orders"],
            "filters": [
                {
                    "field": "segment",
                    "operator": "eq",
                    "value": "Consumer"
                }
            ],
            "dimensions": ["quarter"],
            "periods": [],
            "order_by": [],
            "limit": None
        }

        with self.assertRaisesRegex(
            ValueError,
            "Invented filter detected"
        ):
            validate_query_plan(question, plan)

    def test_grouping_dimension_discards_unknown_placeholder(self):
        catalog = {
            "dataset_id": "custom_dataset",
            "metrics": {
                "loans_count": {
                    "aggregation": "count",
                    "table": "loans",
                    "column": "loan_ref",
                }
            },
            "dimensions": {
                "municipality": {}
            },
            "filters": {
                "municipality": {
                    "operators": ["eq"]
                }
            },
            "date_columns": {},
        }

        question = "Show loans count by municipality."

        plan = {
            "metrics": ["loans_count"],
            "filters": [
                {
                    "field": "municipality",
                    "operator": "eq",
                    "value": "unknown",
                }
            ],
            "dimensions": [],
            "periods": [],
            "order_by": [],
            "limit": None,
        }

        result = validate_query_plan(
            question,
            plan,
            catalog=catalog,
        )

        self.assertIn("municipality", result["dimensions"])
        self.assertEqual(result["filters"], [])

    def test_quarterly_grouping_is_preserved(self):
        question = "Show quarterly refunded orders in 2025."

        plan = {
            "metrics": ["refunded_orders"],
            "filters": [],
            "dimensions": [],
            "periods": [],
            "order_by": [],
            "limit": None
        }

        result = validate_query_plan(question, plan)

        self.assertIn("quarter", result["dimensions"])

    def test_invented_city_filter_is_rejected(self):
        question = "Show cancellation rate by city."

        plan = {
            "metrics": ["cancellation_rate"],
            "filters": [
                {
                    "field": "city",
                    "operator": "eq",
                    "value": "Chennai"
                }
            ],
            "dimensions": ["city"],
            "periods": [],
            "order_by": [],
            "limit": None
        }

        with self.assertRaises(ValueError):
            validate_query_plan(question, plan)


if __name__ == "__main__":
    unittest.main()