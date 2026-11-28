
import unittest

from ingestion.semantic_clarification import (
    get_semantic_clarifications,
)


class TestSemanticClarification(unittest.TestCase):

    def setUp(self):
        self.catalog = {
            "metrics": {
                "sales_amount_sum": {
                    "aggregation": "sum",
                    "table": "sales",
                    "column": "amount",
                },
                "sales_amount_avg": {
                    "aggregation": "avg",
                    "table": "sales",
                    "column": "amount",
                },
                "sales_count": {
                    "aggregation": "count_distinct",
                    "table": "sales",
                    "column": "sale_id",
                },
            },
            "tables": {
                "sales": {
                    "semantic_profiles": {
                        "amount": {
                            "role": "measure",
                            "confidence": 0.65,
                            "field_approval": {
                                "role": "pending",
                            },
                        },
                        "sale_id": {
                            "role": "id",
                            "confidence": 0.95,
                            "field_approval": {
                                "role": "pending",
                            },
                        },
                    }
                }
            },
        }

    def test_detects_pending_role_for_requested_metric(self):
        plan = {"metrics": ["sales_amount_sum"]}

        result = get_semantic_clarifications(
            plan, self.catalog
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["column"], "amount")

    def test_approved_role_does_not_require_clarification(self):
        self.catalog["tables"]["sales"][
            "semantic_profiles"
        ]["amount"]["field_approval"]["role"] = "approved"

        result = get_semantic_clarifications(
            {"metrics": ["sales_amount_sum"]},
            self.catalog,
        )

        self.assertEqual(result, [])

    def test_same_column_is_not_repeated(self):
        plan = {
            "metrics": [
                "sales_amount_sum",
                "sales_amount_avg",
            ]
        }

        result = get_semantic_clarifications(
            plan, self.catalog
        )

        self.assertEqual(len(result), 1)

    def test_count_metric_does_not_require_role_clarification(self):
        result = get_semantic_clarifications(
            {"metrics": ["sales_count"]},
            self.catalog,
        )

        self.assertEqual(result, [])

    def test_unrequested_metrics_are_ignored(self):
        result = get_semantic_clarifications(
            {"metrics": []},
            self.catalog,
        )

        self.assertEqual(result, [])


if __name__ == "__main__":
    unittest.main()
