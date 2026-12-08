
import sqlite3
import unittest

from ingestion.calculated_metrics import (
    add_calculated_metric,
    approve_calculated_metric,
    add_conditional_metric,
    add_ratio_metric,
    approve_metric,
    reject_metric,
)
from sql.plan_compiler import compile_query_plan


def make_catalog():
    approved_measure = {
        "role": "measure",
        "field_approval": {
            "role": "approved",
        },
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
                    "transaction_id": "integer",
                    "revenue": "number",
                    "cost": "number",
                    "region": "string",
                },
                "semantic_profiles": {
                    "revenue": approved_measure,
                    "cost": approved_measure,
                },
            },
        },
        "joins": [],
        "metrics": {},
        "dimensions": {
            "region": {
                "table": "transactions",
                "column": "region",
            },
        },
        "filters": {},
        "default_settings": {
            "root_table": "transactions",
            "max_limit": 500,
            "default_limit": 100,
        },
    }


def make_plan(metric, dimensions=None, order_by=None):
    return {
        "metrics": [metric],
        "filters": [],
        "dimensions": dimensions or [],
        "periods": [],
        "order_by": order_by or [],
        "limit": None,
    }


class TestCalculatedMetricCompiler(unittest.TestCase):

    def make_profit_catalog(self):
        catalog = make_catalog()

        add_calculated_metric(
            catalog=catalog,
            metric_name="profit",
            table_name="transactions",
            expression="revenue - cost",
            aggregation="sum",
        )

        approve_calculated_metric(catalog, "profit")

        return catalog

    def test_pending_metric_is_rejected(self):
        catalog = make_catalog()

        add_calculated_metric(
            catalog=catalog,
            metric_name="profit",
            table_name="transactions",
            expression="revenue - cost",
            aggregation="sum",
        )

        with self.assertRaisesRegex(ValueError, "must be approved"):
            compile_query_plan(
                make_plan("profit"),
                catalog=catalog,
            )

    def test_approved_metric_compiles(self):
        catalog = self.make_profit_catalog()

        sql, params = compile_query_plan(
            make_plan("profit"),
            catalog=catalog,
        )

        self.assertIn("SUM(", sql)
        self.assertIn("revenue", sql)
        self.assertIn("cost", sql)
        self.assertEqual(params, [])

    def test_grouped_calculated_metric_returns_correct_results(self):
        catalog = self.make_profit_catalog()

        sql, params = compile_query_plan(
            make_plan("profit", dimensions=["region"]),
            catalog=catalog,
        )

        connection = sqlite3.connect(":memory:")

        try:
            connection.execute("""
                CREATE TABLE transactions (
                    transaction_id INTEGER,
                    revenue REAL,
                    cost REAL,
                    region TEXT
                )
            """)

            connection.executemany(
                """
                INSERT INTO transactions
                (transaction_id, revenue, cost, region)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (1, 100, 40, "North"),
                    (2, 50, 20, "North"),
                    (3, 80, 30, "South"),
                ],
            )

            results = connection.execute(sql, params).fetchall()

            self.assertEqual(
                dict(results),
                {
                    "North": 90,
                    "South": 50,
                },
            )

        finally:
            connection.close()
    def test_approved_total_revenue_compiles_and_executes(self):
        catalog = make_catalog()

        add_calculated_metric(
            catalog=catalog,
            metric_name="total_revenue_check",
            table_name="transactions",
            expression="revenue",
            aggregation="sum",
        )

        approve_calculated_metric(catalog, "total_revenue_check")

        sql, params = compile_query_plan(
            make_plan(
                "total_revenue_check",
                dimensions=["region"],
            ),
            catalog=catalog,
        )

        connection = sqlite3.connect(":memory:")

        try:
            connection.execute("""
                CREATE TABLE transactions (
                    transaction_id INTEGER,
                    revenue REAL,
                    cost REAL,
                    region TEXT
                )
            """)

            connection.executemany(
                """
                INSERT INTO transactions
                (transaction_id, revenue, cost, region)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (1, 100, 40, "North"),
                    (2, 50, 20, "North"),
                    (3, 80, 30, "South"),
                ],
            )

            results = connection.execute(sql, params).fetchall()

            self.assertEqual(
                dict(results),
                {
                    "North": 150,
                    "South": 80,
                },
            )

        finally:
            connection.close()
    def test_calculated_metric_can_be_used_for_ordering(self):
        catalog = self.make_profit_catalog()

        sql, params = compile_query_plan(
            make_plan(
                "profit",
                dimensions=["region"],
                order_by=[
                    {
                        "field": "profit",
                        "direction": "DESC",
                    }
                ],
            ),
            catalog=catalog,
        )

        self.assertIn("ORDER BY", sql.upper())
        self.assertIn("SUM(", sql)
        self.assertIn("DESC", sql.upper())

    def test_division_by_zero_is_protected(self):
        catalog = make_catalog()

        add_calculated_metric(
            catalog=catalog,
            metric_name="revenue_per_cost",
            table_name="transactions",
            expression="revenue / cost",
            aggregation="sum",
        )

        catalog["metrics"]["revenue_per_cost"][
            "approval_status"
        ] = "approved"

        sql, params = compile_query_plan(
            make_plan("revenue_per_cost"),
            catalog=catalog,
        )

        self.assertIn("NULLIF", sql.upper())

        connection = sqlite3.connect(":memory:")

        try:
            connection.execute("""
                CREATE TABLE transactions (
                    transaction_id INTEGER,
                    revenue REAL,
                    cost REAL,
                    region TEXT
                )
            """)

            connection.executemany(
                """
                INSERT INTO transactions
                (transaction_id, revenue, cost, region)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (1, 100, 10, "North"),
                    (2, 50, 0, "North"),
                ],
            )

            result = connection.execute(sql, params).fetchone()[0]

            self.assertEqual(result, 10)

        finally:
            connection.close()

    def test_conditional_sum_returns_correct_result(self):
        catalog = make_catalog()

        add_conditional_metric(
            catalog=catalog,
            metric_name="north_revenue",
            table_name="transactions",
            column_name="revenue",
            aggregation="sum",
            condition_column="region",
            condition_operator="eq",
            condition_value="North",
        )

        approve_metric(catalog, "north_revenue")

        sql, params = compile_query_plan(
            make_plan("north_revenue"),
            catalog=catalog,
        )

        connection = sqlite3.connect(":memory:")

        try:
            connection.execute("""
                CREATE TABLE transactions (
                    transaction_id INTEGER,
                    revenue REAL,
                    cost REAL,
                    region TEXT
                )
            """)

            connection.executemany(
                """
                INSERT INTO transactions
                (transaction_id, revenue, cost, region)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (1, 100, 40, "North"),
                    (2, 50, 20, "North"),
                    (3, 80, 30, "South"),
                ],
            )

            result = connection.execute(sql, params).fetchone()[0]
            self.assertEqual(result, 150)

        finally:
            connection.close()

    def test_ratio_of_conditional_metrics_returns_correct_result(self):
        catalog = make_catalog()

        add_conditional_metric(
            catalog=catalog,
            metric_name="north_revenue",
            table_name="transactions",
            column_name="revenue",
            aggregation="sum",
            condition_column="region",
            condition_operator="eq",
            condition_value="North",
        )

        add_conditional_metric(
            catalog=catalog,
            metric_name="north_transactions",
            table_name="transactions",
            column_name="transaction_id",
            aggregation="count_distinct",
            condition_column="region",
            condition_operator="eq",
            condition_value="North",
        )

        approve_metric(catalog, "north_revenue")
        approve_metric(catalog, "north_transactions")

        add_ratio_metric(
            catalog=catalog,
            metric_name="north_average_revenue",
            numerator="north_revenue",
            denominator="north_transactions",
            multiplier=1,
            rounding=2,
        )

        approve_metric(catalog, "north_average_revenue")

        sql, params = compile_query_plan(
            make_plan("north_average_revenue"),
            catalog=catalog,
        )

        connection = sqlite3.connect(":memory:")

        try:
            connection.execute("""
                CREATE TABLE transactions (
                    transaction_id INTEGER,
                    revenue REAL,
                    cost REAL,
                    region TEXT
                )
            """)

            connection.executemany(
                """
                INSERT INTO transactions
                (transaction_id, revenue, cost, region)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (1, 100, 40, "North"),
                    (2, 50, 20, "North"),
                    (3, 80, 30, "South"),
                ],
            )

            result = connection.execute(sql, params).fetchone()[0]
            self.assertEqual(result, 75.0)

        finally:
            connection.close()


if __name__ == "__main__":
    unittest.main()
