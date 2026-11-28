
import unittest
from unittest.mock import patch

from sql.query_plan import (
    build_query_plan_prompt,
    validate_query_plan,
)


class TestQueryPlanAdditional(unittest.TestCase):

    def base_plan(self):
        return {
            "metrics": ["completed_revenue"],
            "filters": [],
            "dimensions": [],
            "periods": [],
            "order_by": [],
            "limit": None,
        }

    def test_empty_question_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Original question"):
            validate_query_plan("  ", self.base_plan())

    def test_non_dictionary_plan_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "dictionary"):
            validate_query_plan("Show revenue", [])

    def test_filters_must_be_a_list(self):
        plan = self.base_plan()
        plan["filters"] = None

        with self.assertRaisesRegex(ValueError, "filters must be a list"):
            validate_query_plan("Show revenue", plan)

    def test_dimensions_must_be_a_list(self):
        plan = self.base_plan()
        plan["dimensions"] = None

        with self.assertRaisesRegex(ValueError, "dimensions must be a list"):
            validate_query_plan("Show revenue", plan)

    def test_invalid_filter_structure_is_rejected(self):
        plan = self.base_plan()
        plan["filters"] = ["Delhi"]

        with self.assertRaisesRegex(ValueError, "Invalid filter structure"):
            validate_query_plan("Show revenue in Delhi", plan)

    def test_empty_filter_value_is_rejected(self):
        plan = self.base_plan()
        plan["filters"] = [{
            "field": "city",
            "operator": "eq",
            "value": " ",
        }]

        with self.assertRaisesRegex(ValueError, "Empty filter value"):
            validate_query_plan("Show revenue", plan)

    def test_punctuation_only_filter_value_is_rejected(self):
        plan = self.base_plan()
        plan["filters"] = [{
            "field": "city",
            "operator": "eq",
            "value": "!!!",
        }]

        with self.assertRaisesRegex(ValueError, "Invalid filter value"):
            validate_query_plan("Show revenue !!!", plan)

    def test_segment_dimension_is_added_automatically(self):
        plan = self.base_plan()

        result = validate_query_plan(
            "Show completed revenue by customer segment",
            plan,
        )

        self.assertIn("segment", result["dimensions"])

    def test_quarter_dimension_is_added_automatically(self):
        plan = self.base_plan()

        result = validate_query_plan(
            "Show completed revenue quarterly",
            plan,
        )

        self.assertIn("quarter", result["dimensions"])

    def test_invented_filter_is_rejected(self):
        plan = self.base_plan()
        plan["filters"] = [{
            "field": "city",
            "operator": "eq",
            "value": "Atlantis",
        }]

        with self.assertRaisesRegex(ValueError, "Invented filter"):
            validate_query_plan("Show revenue in Delhi", plan)

    def test_duplicate_filters_are_removed(self):
        plan = self.base_plan()
        plan["filters"] = [
            {
                "field": "city",
                "operator": "eq",
                "value": "Delhi",
            },
            {
                "field": "city",
                "operator": "eq",
                "value": "delhi",
            },
        ]

        result = validate_query_plan(
            "Show revenue in Delhi",
            plan,
        )

        self.assertEqual(len(result["filters"]), 1)

    def test_prompt_contains_database_context(self):
        catalog = {
            "dataset_id": "test_dataset",
            "dataset_name": "Test Dataset",
            "tables": {
                "records": {
                    "columns": ["record_id", "region"]
                }
            },
            "joins": [],
            "metrics": {
                "record_count": {
                    "aggregation": "count"
                }
            },
            "date_columns": {},
            "dimensions": {
                "region": {}
            },
            "filters": {
                "region": {}
            },
        }

        prompt = build_query_plan_prompt(
            "Show records by region",
            catalog=catalog
        )

        self.assertIn("Test Dataset", prompt)
        self.assertIn("records", prompt)
        self.assertIn("record_id", prompt)
        self.assertIn("record_count", prompt)
        self.assertIn("region", prompt)
        self.assertIn("AVAILABLE DATE COLUMNS:", prompt)
        self.assertIn("Show records by region", prompt)


if __name__ == "__main__":
    unittest.main()
