import unittest

from catalog.catalog_loader import load_catalog
from evaluation.run_hr_pipeline_benchmark import (
    CATALOG_PATH,
    load_benchmark_catalog,
    rows_match,
)
from sql.plan_compiler import compile_query_plan


class TestBenchmarkRowComparison(unittest.TestCase):

    def test_unordered_grouped_rows_ignore_row_order(self):
        actual = [["West", 120.0], ["East", 95.5], [None, 0]]
        expected = [[None, 0.0], ["East", 95.5], ["West", 120]]

        matched, details = rows_match(
            actual,
            expected,
            sql="SELECT region, AVG(balance) FROM accounts GROUP BY region",
        )

        self.assertTrue(matched, details)

    def test_ordered_ranking_rows_keep_positional_comparison(self):
        actual = [["West", 120], ["East", 95]]
        expected = [["East", 95], ["West", 120]]

        matched, details = rows_match(
            actual,
            expected,
            sql="SELECT region, total FROM results ORDER BY total DESC",
        )

        self.assertFalse(matched)
        self.assertIn("row 1", details)

    def test_unordered_rows_handle_mixed_types_nulls_and_duplicates(self):
        actual = [[1, None], ["1", "value"], [1, None]]
        expected = [["1", "value"], [1.0, None], [1, None]]

        matched, details = rows_match(actual, expected)

        self.assertTrue(matched, details)

    def test_row_and_column_counts_are_still_validated(self):
        self.assertEqual(
            rows_match([[1]], [[1], [2]])[1],
            "Row count mismatch",
        )
        self.assertEqual(
            rows_match([[1]], [[1, 2]])[1],
            "Column count mismatch at row 1",
        )


class TestBenchmarkRowLimit(unittest.TestCase):

    @staticmethod
    def listing_plan():
        return {
            "query_type": "listing",
            "metrics": [],
            "filters": [],
            "dimensions": ["employee_id"],
            "periods": [],
            "order_by": [],
            "limit": None,
        }

    def test_benchmark_uses_catalog_max_without_mutating_production_default(self):
        production_catalog = load_catalog(CATALOG_PATH)
        benchmark_catalog = load_benchmark_catalog()

        self.assertEqual(production_catalog["default_settings"]["default_limit"], 100)
        self.assertEqual(
            benchmark_catalog["default_settings"]["default_limit"],
            benchmark_catalog["default_settings"]["max_limit"],
        )
        self.assertEqual(production_catalog["default_settings"]["default_limit"], 100)

        production_sql, _ = compile_query_plan(
            self.listing_plan(), catalog=production_catalog
        )
        benchmark_sql, _ = compile_query_plan(
            self.listing_plan(), catalog=benchmark_catalog
        )

        self.assertIn("LIMIT 100", production_sql)
        self.assertIn(
            f"LIMIT {benchmark_catalog['default_settings']['max_limit']}",
            benchmark_sql,
        )
        self.assertNotIn("LIMIT 100\n", benchmark_sql)


if __name__ == "__main__":
    unittest.main()
