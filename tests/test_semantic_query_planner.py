
import unittest

from sql.query_plan import validate_query_plan


def make_catalog(metric_name, aggregation, column_name, role,
                 role_approval, percentage_scale=None,
                 percentage_approval="pending"):

    return {
        "dimensions": {},
        "filters": {},
        "date_columns": {},
        "metrics": {
            metric_name: {
                "aggregation": aggregation,
                "table": "sample",
                "column": column_name,
            }
        },
        "tables": {
            "sample": {
                "semantic_profiles": {
                    column_name: {
                        "role": role,
                        "percentage_scale": percentage_scale,
                        "field_approval": {
                            "role": role_approval,
                            "percentage_scale": percentage_approval,
                        },
                    }
                }
            }
        },
    }


def make_plan():
    return {
        "metrics": [],
        "filters": [],
        "dimensions": [],
        "periods": [],
        "order_by": [],
        "limit": None,
    }


class TestSemanticQueryPlanner(unittest.TestCase):

    def test_approved_id_metric_is_excluded(self):
        catalog = make_catalog(
            "branch_code_sum", "sum", "branch_code",
            "id", "approved"
        )

        result = validate_query_plan(
            "Show total branch code", make_plan(), catalog
        )

        self.assertEqual(result["metrics"], [])

    def test_approved_percentage_sum_is_excluded(self):
        catalog = make_catalog(
            "completion_rate_sum", "sum", "completion_rate",
            "measure", "approved", "0_to_100", "approved"
        )

        result = validate_query_plan(
            "Show total completion rate", make_plan(), catalog
        )

        self.assertEqual(result["metrics"], [])

    def test_pending_semantics_do_not_exclude_metric(self):
        catalog = make_catalog(
            "completion_rate_sum", "sum", "completion_rate",
            "measure", "pending"
        )

        result = validate_query_plan(
            "Show total completion rate", make_plan(), catalog
        )

        self.assertEqual(
            result["metrics"], ["completion_rate_sum"]
        )

    def test_approved_measure_remains_available(self):
        catalog = make_catalog(
            "revenue_sum", "sum", "revenue",
            "measure", "approved"
        )

        result = validate_query_plan(
            "Show total revenue", make_plan(), catalog
        )

        self.assertEqual(result["metrics"], ["revenue_sum"])


if __name__ == "__main__":
    unittest.main()
