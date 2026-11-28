import unittest
import sqlite3
from sql.text_to_sql import execute
from unittest.mock import patch

from sql.llm_text_to_sql import generate_sql
from sql.text_to_sql import validate_sql, build_known_sql


class TestLLMSQLRetry(unittest.TestCase):

    @patch(
        "sql.llm_text_to_sql.generate",
        side_effect=[
            "This is not valid SQL",
            """
            SELECT SUM(revenue) AS completed_revenue
            FROM orders
            WHERE status = 'Completed'
              AND order_date >= '2025-01-01'
              AND order_date < '2026-01-01'
            LIMIT 10
            """,
        ],
    )
    def test_retries_after_invalid_sql(self, mock_generate):
        result = generate_sql("Show completed revenue for 2025")

        self.assertIn("SELECT", result.upper())
        self.assertIn("2025-01-01", result)
        self.assertIn("2026-01-01", result)
        self.assertEqual(mock_generate.call_count, 2)

    @patch(
        "sql.llm_text_to_sql.generate",
        side_effect=[
            "This is not valid SQL",
            "This is also not valid SQL",
        ],
    )
    def test_fails_after_two_invalid_attempts(self, mock_generate):
        with self.assertRaisesRegex(
            ValueError,
            "SQL generation failed after two attempts",
        ):
            generate_sql("Show completed revenue for 2025")

        self.assertEqual(mock_generate.call_count, 2)


class TestSQLValidation(unittest.TestCase):

    def test_allows_select(self):
        validate_sql("SELECT COUNT(*) FROM orders")

    def test_allows_cte(self):
        validate_sql(
            "WITH totals AS (SELECT COUNT(*) AS n FROM orders) "
            "SELECT n FROM totals"
        )

    def test_rejects_unsafe_queries(self):
        unsafe_queries = [
            "UPDATE orders SET status = 'Completed'",
            "DROP TABLE orders",
            "ATTACH DATABASE 'other.db' AS other",
            "SELECT * FROM orders; SELECT * FROM customers",
        ]

        for query in unsafe_queries:
            with self.subTest(query=query):
                with self.assertRaises(ValueError):
                    validate_sql(query)

    def test_allows_blocked_keywords_inside_string_literals(self):
        query = """
        SELECT 'DELETE', 'UPDATE', 'DROP', 'INSERT'
        """
        validate_sql(query)

    def test_allows_blocked_keywords_inside_comments(self):
        query = """
        SELECT order_id
        FROM orders
        -- DELETE FROM orders
        /* DROP TABLE customers */
        """
        validate_sql(query)

    def test_allows_semicolon_inside_string_literal(self):
        query = "SELECT 'hello; world'"
        validate_sql(query)

    def test_still_rejects_unsafe_keywords(self):
        queries = [
            "SELECT * FROM orders; DROP TABLE orders",
            "SELECT * FROM orders WHERE order_id IN (DELETE)",
        ]

        for query in queries:
            with self.subTest(query=query):
                with self.assertRaises(ValueError):
                    validate_sql(query)


class TestSQLExecutionSecurity(unittest.TestCase):

    def test_allows_read_query(self):
        columns, rows = execute(
            "SELECT COUNT(*) AS total_orders FROM orders"
        )

        self.assertIn("total_orders", columns)
        self.assertEqual(len(rows), 1)

    def test_rejects_write_query(self):
        with self.assertRaises(ValueError):
            execute(
                "UPDATE orders SET status = 'Completed'"
            )

    def test_blocks_unauthorized_table(self):
        with self.assertRaises(sqlite3.DatabaseError):
            execute(
                "SELECT name FROM sqlite_master"
            )

    def test_blocks_unauthorized_function(self):
        with self.assertRaises(sqlite3.DatabaseError):
            execute(
                "SELECT random() FROM orders LIMIT 1"
            )


    def test_enforces_maximum_row_limit(self):
        query = """
        WITH RECURSIVE numbers(x) AS (
            SELECT 1
            UNION ALL
            SELECT x + 1 FROM numbers WHERE x < 5001
        )
        SELECT x FROM numbers
        """

        with self.assertRaisesRegex(ValueError, "5000-row limit"):
            execute(query)

    def test_enforces_query_timeout(self):
        query = """
        WITH RECURSIVE numbers(x) AS (
            SELECT 1
            UNION ALL
            SELECT x + 1 FROM numbers
        )
        SELECT SUM(x) FROM numbers
        """

        with self.assertRaises(TimeoutError):
            execute(query)

class TestKnownSQLYearComparisons(unittest.TestCase):

    def test_revenue_comparison_with_custom_years(self):
        sql = build_known_sql("Compare revenue in 2023 vs 2024")

        self.assertIsNotNone(sql)
        self.assertIn("2023-01-01", sql)
        self.assertIn("2025-01-01", sql)
        self.assertIn("revenue_2023", sql)

    def test_aov_comparison_with_custom_years(self):
        sql = build_known_sql("Compare average order value in 2023 vs 2024")

        self.assertIsNotNone(sql)
        self.assertIn("2023", sql)
        self.assertIn("2024", sql)

    def test_cancellation_rate_comparison_with_custom_years(self):
        sql = build_known_sql("Compare cancellation rate in 2023 vs 2024")

        self.assertIsNotNone(sql)
        self.assertIn("2023", sql)
        self.assertIn("2024", sql)

    def test_refund_rate_comparison_with_custom_years(self):
        sql = build_known_sql("Compare refund rate in 2023 vs 2024")

        self.assertIsNotNone(sql)
        self.assertIn("2023", sql)
        self.assertIn("2024", sql)

    def test_different_city_different_year_revenue_comparison(self):
        sql = build_known_sql(
            "Compare completed revenue for Delhi in 2024 and Mumbai in 2025"
        )

        self.assertIsNotNone(sql)
        self.assertIn("LOWER(c.city) = 'delhi'", sql)
        self.assertIn("LOWER(c.city) = 'mumbai'", sql)
        self.assertIn("2024-01-01", sql)
        self.assertIn("2025-01-01", sql)
        self.assertIn("UNION ALL", sql)

    def test_different_cities_same_year_revenue_comparison(self):
        sql = build_known_sql(
            "Compare completed revenue for Delhi and Mumbai in 2024"
        )

        self.assertIsNotNone(sql)
        self.assertIn("LOWER(c.city) = 'delhi'", sql)
        self.assertIn("LOWER(c.city) = 'mumbai'", sql)
        self.assertIn("2024-01-01", sql)
        self.assertIn("UNION ALL", sql)


    def test_different_cities_different_quarters(self):
        sql = build_known_sql(
            "Compare completed revenue for Delhi Q1 2024 and Mumbai Q1 2025"
        )

        self.assertIsNotNone(sql)
        self.assertIn("LOWER(c.city) = 'delhi'", sql)
        self.assertIn("LOWER(c.city) = 'mumbai'", sql)
        self.assertIn("2024-01-01", sql)
        self.assertIn("2024-04-01", sql)
        self.assertIn("2025-01-01", sql)
        self.assertIn("2025-04-01", sql)
        self.assertIn("'Q1' AS quarter", sql)
        self.assertIn("UNION ALL", sql)

    def test_different_cities_same_quarter(self):
        sql = build_known_sql(
            "Compare completed revenue for Delhi and Mumbai in Q2 2024"
        )

        self.assertIsNotNone(sql)
        self.assertIn("LOWER(c.city) = 'delhi'", sql)
        self.assertIn("LOWER(c.city) = 'mumbai'", sql)
        self.assertIn("2024-04-01", sql)
        self.assertIn("2024-07-01", sql)
        self.assertIn("'Q2' AS quarter", sql)
        self.assertIn("UNION ALL", sql)

    def test_same_city_different_quarters(self):
        sql = build_known_sql(
            "Compare completed revenue for Delhi Q1 2024 and Delhi Q2 2024"
        )

        self.assertIsNotNone(sql)
        self.assertIn("LOWER(c.city) = 'delhi'", sql)
        self.assertIn("2024-01-01", sql)
        self.assertIn("2024-04-01", sql)
        self.assertIn("2024-07-01", sql)
        self.assertIn("'Q1' AS quarter", sql)
        self.assertIn("'Q2' AS quarter", sql)
        self.assertIn("UNION ALL", sql)


    def test_three_year_comparison_is_rejected(self):
        sql = build_known_sql("Compare revenue in 2023, 2024 and 2025")

        self.assertIsNone(sql)

    def test_year_replacement_preserves_unrelated_numbers(self):
        from sql.text_to_sql import replace_year_token

        sql = "SELECT 2024 AS year, 12024 AS amount, 20240 AS code"

        result = replace_year_token(sql, 2024, "2030")

        self.assertEqual(
            result,
            "SELECT 2030 AS year, 12024 AS amount, 20240 AS code"
        )

    def test_year_replacement_updates_date_and_alias(self):
        from sql.text_to_sql import replace_year_token

        sql = "SELECT '2024-01-01' AS date, revenue_2024 FROM orders"

        result = replace_year_token(sql, 2024, "2030")

        self.assertEqual(
            result,
            "SELECT '2030-01-01' AS date, revenue_2030 FROM orders"
        )

    def test_customer_count_by_segment_and_year_uses_parameters(self):
        sql, params = build_known_sql(
            "How many customers are in the corporate segment in 2025?",
            return_params=True
        )

        self.assertIn("COUNT(DISTINCT c.customer_id)", sql)
        self.assertIn("JOIN orders o", sql)
        self.assertEqual(
            params,
            ["2025-01-01", "2026-01-01", "corporate"]
        )
        self.assertEqual(sql.count("?"), len(params))

if __name__ == "__main__":
    unittest.main()
