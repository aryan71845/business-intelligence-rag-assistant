
import unittest
from copy import deepcopy
from unittest.mock import patch

from sql.plan_compiler import (
    compile_query_plan,
    get_catalog,
    _validate_metric_semantics,
)

class TestPlanCompiler(unittest.TestCase):

    def test_refunded_orders_by_segment_and_quarter(self):
        plan = {
            "metrics": ["refunded_orders"],
            "filters": [],
            "dimensions": ["quarter", "segment"],
            "periods": [
                {
                    "label": "2025",
                    "start_date": "2025-01-01",
                    "end_date": "2026-01-01"
                }
            ],
            "order_by": [],
            "limit": None
        }

        sql, params = compile_query_plan(plan)

        self.assertIn("GROUP BY", sql.upper())
        self.assertIn("quarter", sql.lower())
        self.assertIn("segment", sql.lower())
        self.assertIn("Refunded", params)
        self.assertIn("2025-01-01", params)
        self.assertIn("2026-01-01", params)

    def test_completed_revenue_by_category(self):
        plan = {
            "metrics": ["completed_revenue"],
            "filters": [],
            "dimensions": ["category"],
            "periods": [
                {
                    "label": "2025",
                    "start_date": "2025-01-01",
                    "end_date": "2026-01-01"
                }
            ],
            "order_by": [],
            "limit": None
        }

        sql, params = compile_query_plan(plan)

        self.assertIn("category", sql.lower())
        self.assertIn("completed", sql.lower())
        self.assertIn("GROUP BY", sql.upper())
        self.assertIn("Completed", params)
        self.assertIn("2025-01-01", params)
        self.assertIn("2026-01-01", params)

    def test_unsupported_metric_is_rejected(self):
        plan = {
            "metrics": ["fake_metric"],
            "filters": [],
            "dimensions": [],
            "periods": [],
            "order_by": [],
            "limit": None
        }

        with self.assertRaises(ValueError):
            compile_query_plan(plan)

    def test_listing_query_cannot_order_by_aggregate_metric(self):
        plan = {
            "query_type": "listing",
            "metrics": [],
            "filters": [],
            "dimensions": ["category"],
            "periods": [],
            "order_by": [
                {
                    "field": "total_orders",
                    "direction": "DESC",
                }
            ],
            "limit": 5,
        }

        with self.assertRaisesRegex(
            ValueError,
            "Listing queries cannot order by aggregate metrics",
        ):
            compile_query_plan(plan)


    def test_listing_query_cannot_order_by_ratio_metric(self):
        catalog = get_catalog()
        plan = {
            "query_type": "listing",
            "metrics": [],
            "filters": [],
            "dimensions": ["category"],
            "periods": [],
            "order_by": [
                {
                    "field": "cancellation_rate",
                    "direction": "DESC",
                }
            ],
            "limit": 5,
        }

        with self.assertRaisesRegex(
            ValueError,
            "Listing queries cannot order by aggregate metrics",
        ):
            compile_query_plan(plan, catalog=catalog)

    def test_grouped_aggregation_can_use_ratio_metric(self):
        catalog = get_catalog()
        plan = {
            "query_type": "aggregation",
            "metrics": ["cancellation_rate"],
            "filters": [],
            "dimensions": ["category"],
            "periods": [],
            "order_by": [
                {
                    "field": "cancellation_rate",
                    "direction": "DESC",
                }
            ],
            "limit": 5,
        }

        sql, params = compile_query_plan(plan, catalog=catalog)

        self.assertIn("GROUP BY", sql.upper())
        self.assertIn("ORDER BY", sql.upper())


    def test_listing_query_with_metrics_is_rejected(self):
        catalog = get_catalog()
        plan = {
            "query_type": "listing",
            "metrics": ["total_orders"],
            "filters": [],
            "dimensions": ["category"],
            "periods": [],
            "order_by": [],
            "limit": 5,
        }

        with self.assertRaisesRegex(
            ValueError,
            "Listing queries must not contain aggregation metrics",
        ):
            compile_query_plan(plan, catalog=catalog)

    def test_unsupported_dimension_is_rejected(self):
        plan = {
            "metrics": ["total_orders"],
            "filters": [],
            "dimensions": ["fake_dimension"],
            "periods": [],
            "order_by": [],
            "limit": None
        }

        with self.assertRaises(ValueError):
            compile_query_plan(plan)

    def test_duplicate_metrics_are_rejected(self):
        plan = {
            "metrics": ["total_orders", "total_orders"],
            "filters": [],
            "dimensions": [],
            "periods": [],
            "order_by": [],
            "limit": None
        }

        with self.assertRaises(ValueError):
            compile_query_plan(plan)
    def test_duplicate_dimensions_are_rejected(self):
        plan = {
            "metrics": ["total_orders"],
            "filters": [],
            "dimensions": ["city", "city"],
            "periods": [],
            "order_by": [],
            "limit": None
        }

        with self.assertRaises(ValueError):
            compile_query_plan(plan)
    def test_invalid_limit_is_rejected(self):
        plan = {
            "metrics": ["total_orders"],
            "filters": [],
            "dimensions": [],
            "periods": [],
            "order_by": [],
            "limit": 1000
        }

        with self.assertRaises(ValueError):
            compile_query_plan(plan)

    def test_boolean_limit_is_rejected(self):
        plan = {
            "metrics": ["total_orders"],
            "filters": [],
            "dimensions": [],
            "periods": [],
            "order_by": [],
            "limit": True
        }
        with self.assertRaises(ValueError):
            compile_query_plan(plan)

    def test_invalid_filter_field_is_rejected(self):
        plan = {
            "metrics": ["total_orders"],
            "filters": [
                {"field": "fake_field", "operator": "eq", "value": "Delhi"}
            ],
            "dimensions": [],
            "periods": [],
            "order_by": [],
            "limit": None
        }
        with self.assertRaises(ValueError):
            compile_query_plan(plan)

    def test_invalid_filter_operator_is_rejected(self):
        plan = {
            "metrics": ["total_orders"],
            "filters": [
                {"field": "city", "operator": "contains", "value": "Delhi"}
            ],
            "dimensions": [],
            "periods": [],
            "order_by": [],
            "limit": None
        }
        with self.assertRaises(ValueError):
            compile_query_plan(plan)

    def test_empty_filter_value_is_rejected(self):
        plan = {
            "metrics": ["total_orders"],
            "filters": [
                {"field": "city", "operator": "eq", "value": ""}
            ],
            "dimensions": [],
            "periods": [],
            "order_by": [],
            "limit": None
        }
        with self.assertRaises(ValueError):
            compile_query_plan(plan)

    def test_multiple_periods_are_rejected(self):
        plan = {
            "metrics": ["total_orders"],
            "filters": [],
            "dimensions": [],
            "periods": [
                {
                    "label": "2024",
                    "start_date": "2024-01-01",
                    "end_date": "2025-01-01"
                },
                {
                    "label": "2025",
                    "start_date": "2025-01-01",
                    "end_date": "2026-01-01"
                }
            ],
            "order_by": [],
            "limit": None
        }
        with self.assertRaises(ValueError):
            compile_query_plan(plan)

    def test_invalid_period_date_is_rejected(self):
        plan = {
            "metrics": ["total_orders"],
            "filters": [],
            "dimensions": [],
            "periods": [
                {
                    "label": "2025",
                    "start_date": "2025-13-01",
                    "end_date": "2026-01-01"
                }
            ],
            "order_by": [],
            "limit": None
        }
        with self.assertRaises(ValueError):
            compile_query_plan(plan)

    def test_reversed_period_dates_are_rejected(self):
        plan = {
            "metrics": ["total_orders"],
            "filters": [],
            "dimensions": [],
            "periods": [
                {
                    "label": "2025",
                    "start_date": "2026-01-01",
                    "end_date": "2025-01-01"
                }
            ],
            "order_by": [],
            "limit": None
        }
        with self.assertRaises(ValueError):
            compile_query_plan(plan)

    def test_invalid_order_direction_is_rejected(self):
        plan = {
            "metrics": ["total_orders"],
            "filters": [],
            "dimensions": [],
            "periods": [],
            "order_by": [
                {"field": "total_orders", "direction": "SIDEWAYS"}
            ],
            "limit": None
        }
        with self.assertRaises(ValueError):
            compile_query_plan(plan)

class TestPlanCompilerAdditional(unittest.TestCase):

    def base_plan(self):
        return {
            "metrics": ["total_orders"],
            "filters": [],
            "dimensions": [],
            "periods": [],
            "order_by": [],
            "limit": None,
        }

    def test_non_object_plan_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "JSON object"):
            compile_query_plan([])

    def test_missing_metrics_is_rejected(self):
        plan = self.base_plan()
        plan["metrics"] = []

        with self.assertRaisesRegex(
            ValueError,
            "metric or distinct dimension",
        ):
            compile_query_plan(plan)
    def test_distinct_dimension_compiles_without_metrics(self):
        plan = self.base_plan()
        plan["metrics"] = []
        plan["distinct_dimensions"] = ["city"]

        sql, params = compile_query_plan(plan)

        self.assertIn("COUNT(DISTINCT", sql.upper())
        self.assertIn("DISTINCT_CITY", sql.upper())
        self.assertNotIn("GROUP BY", sql.upper())
        self.assertIn("FROM CUSTOMERS", sql.upper())

    def test_grouped_distinct_dimension_compiles(self):
        plan = self.base_plan()
        plan["metrics"] = []
        plan["dimensions"] = ["segment"]
        plan["distinct_dimensions"] = ["city"]

        sql, params = compile_query_plan(plan)

        self.assertIn("COUNT(DISTINCT", sql.upper())
        self.assertIn("DISTINCT_CITY", sql.upper())
        self.assertIn("GROUP BY", sql.upper())
        self.assertIn("SEGMENT", sql.upper())

    def test_unsupported_distinct_dimension_is_rejected(self):
        plan = self.base_plan()
        plan["metrics"] = []
        plan["distinct_dimensions"] = ["unknown_dimension"]

        with self.assertRaisesRegex(
            ValueError,
            "Unsupported distinct dimension",
        ):
            compile_query_plan(plan)

    def test_duplicate_distinct_dimensions_are_rejected(self):
        plan = self.base_plan()
        plan["metrics"] = []
        plan["distinct_dimensions"] = ["city", "city"]

        with self.assertRaisesRegex(
            ValueError,
            "Duplicate distinct dimensions",
        ):
            compile_query_plan(plan)

    def test_listing_query_compiles_without_metrics(self):
        plan = self.base_plan()
        plan["query_type"] = "listing"
        plan["metrics"] = []
        plan["dimensions"] = ["city"]

        sql, params = compile_query_plan(plan)

        self.assertTrue(sql.upper().startswith("SELECT "))
        self.assertNotIn("SELECT DISTINCT", sql.upper())
        self.assertIn("city", sql.lower())
        self.assertNotIn("GROUP BY", sql.upper())

    def test_non_object_filter_is_rejected(self):
        plan = self.base_plan()
        plan["filters"] = ["invalid"]

        with self.assertRaisesRegex(ValueError, "filter must be an object"):
            compile_query_plan(plan)

    def test_city_filter_is_normalised(self):
        plan = self.base_plan()
        plan["filters"] = [{
            "field": "city",
            "operator": "eq",
            "value": "delhi",
        }]

        with patch(
            "sql.plan_compiler.get_distinct_values",
            return_value=["Delhi", "Mumbai"],
        ):
            sql, params = compile_query_plan(plan)

        self.assertIn("LOWER(c.city)", sql)
        self.assertIn("Delhi", params)
        self.assertIn("JOIN customers", sql)

    def test_unknown_status_is_rejected(self):
        plan = self.base_plan()
        plan["filters"] = [{
            "field": "status",
            "operator": "eq",
            "value": "pending",
        }]

        with self.assertRaisesRegex(ValueError, "Unknown order status"):
            compile_query_plan(plan)

    def test_status_is_normalised(self):
        plan = self.base_plan()
        plan["filters"] = [{
            "field": "status",
            "operator": "eq",
            "value": "completed",
        }]

        sql, params = compile_query_plan(plan)

        self.assertIn("Completed", params)

    def make_numeric_catalog(self):
        catalog = deepcopy(get_catalog())

        catalog["filters"]["revenue"] = {
            "table": "orders",
            "column": "revenue",
            "type": "number",
            "operators": ["eq", "gt", "gte", "lt", "lte"],
        }

        return catalog

    def test_numeric_greater_than_filter_compiles(self):
        plan = self.base_plan()
        plan["filters"] = [{
            "field": "revenue",
            "operator": "gt",
            "value": "100000",
        }]

        sql, params = compile_query_plan(
            plan, catalog=self.make_numeric_catalog()
        )

        self.assertIn("o.revenue >", sql)
        self.assertEqual(params, [100000.0])

    def test_numeric_less_than_filter_compiles(self):
        plan = self.base_plan()
        plan["filters"] = [{
            "field": "revenue",
            "operator": "lt",
            "value": "80000",
        }]

        sql, params = compile_query_plan(
            plan, catalog=self.make_numeric_catalog()
        )

        self.assertIn("o.revenue <", sql)
        self.assertEqual(params, [80000.0])

    def test_numeric_greater_than_or_equal_filter_compiles(self):
        plan = self.base_plan()
        plan["filters"] = [{
            "field": "revenue",
            "operator": "gte",
            "value": "120000",
        }]

        sql, params = compile_query_plan(
            plan, catalog=self.make_numeric_catalog()
        )

        self.assertIn("o.revenue >=", sql)
        self.assertEqual(params, [120000.0])

    def test_numeric_equal_filter_compiles(self):
        plan = self.base_plan()
        plan["filters"] = [{
            "field": "revenue",
            "operator": "eq",
            "value": "90000",
        }]

        sql, params = compile_query_plan(
            plan, catalog=self.make_numeric_catalog()
        )

        self.assertIn("o.revenue =", sql)
        self.assertEqual(params, [90000.0])

    def test_numeric_range_filters_compile(self):
        plan = self.base_plan()
        plan["filters"] = [
            {
                "field": "revenue",
                "operator": "gte",
                "value": "50000",
            },
            {
                "field": "revenue",
                "operator": "lte",
                "value": "100000",
            },
        ]

        sql, params = compile_query_plan(
            plan, catalog=self.make_numeric_catalog()
        )

        self.assertIn("o.revenue >=", sql)
        self.assertIn("o.revenue <=", sql)
        self.assertIn("AND", sql)
        self.assertEqual(params, [50000.0, 100000.0])

    def test_non_object_period_is_rejected(self):
        plan = self.base_plan()
        plan["periods"] = ["invalid"]

        with self.assertRaisesRegex(ValueError, "period must be an object"):
            compile_query_plan(plan)

    def test_missing_period_dates_are_rejected(self):
        plan = self.base_plan()
        plan["periods"] = [{
            "start_date": "2025-01-01",
        }]

        with self.assertRaisesRegex(ValueError, "dates must be strings"):
            compile_query_plan(plan)

    def test_non_object_order_by_is_rejected(self):
        plan = self.base_plan()
        plan["order_by"] = ["invalid"]

        with self.assertRaisesRegex(ValueError, "order_by item must be an object"):
            compile_query_plan(plan)

    def test_default_limit_is_applied(self):
        plan = self.base_plan()

        sql, params = compile_query_plan(plan)

        self.assertIn("LIMIT 500", sql)

    def test_product_join_is_added_for_category(self):
        plan = self.base_plan()
        plan["dimensions"] = ["category"]

        sql, params = compile_query_plan(plan)

        self.assertIn("JOIN products", sql)
        self.assertIn("p.category AS category", sql)

    def test_customer_join_is_added_for_segment(self):
        plan = self.base_plan()
        plan["dimensions"] = ["segment"]

        sql, params = compile_query_plan(plan)

        self.assertIn("JOIN customers", sql)
        self.assertIn("c.segment AS segment", sql)

    def test_validate_sql_rejection_is_propagated(self):
        plan = self.base_plan()

        with patch(
            "sql.plan_compiler.validate_sql",
            side_effect=ValueError("Unsafe SQL"),
        ):
            with self.assertRaisesRegex(ValueError, "Unsafe SQL"):
                compile_query_plan(plan)


class TestSemanticEnforcement(unittest.TestCase):

    def make_catalog(self, role, aggregation="sum",
                     percentage_scale=None,
                     role_approval="approved",
                     percentage_approval="pending"):

        return {
            "metrics": {
                "test_metric": {
                    "table": "test_table",
                    "column": "test_column",
                    "aggregation": aggregation,
                }
            },
            "tables": {
                "test_table": {
                    "semantic_profiles": {
                        "test_column": {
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

    def test_approved_id_cannot_be_aggregated(self):
        catalog = self.make_catalog(role="id")

        with self.assertRaisesRegex(ValueError, "not as a measure"):
            _validate_metric_semantics("test_metric", catalog)

    def test_pending_semantics_do_not_block_aggregation(self):
        catalog = self.make_catalog(
            role="id",
            role_approval="pending",
        )

        _validate_metric_semantics("test_metric", catalog)

    def test_approved_percentage_cannot_be_summed(self):
        catalog = self.make_catalog(
            role="measure",
            percentage_scale="0-100",
            percentage_approval="approved",
        )

        with self.assertRaisesRegex(ValueError, "cannot sum a percentage"):
            _validate_metric_semantics("test_metric", catalog)

    def test_approved_measure_can_be_aggregated(self):
        catalog = self.make_catalog(role="measure")

        _validate_metric_semantics("test_metric", catalog)
class TestSemanticCompilerIntegration(unittest.TestCase):

    def make_catalog(self, column, role, role_approval,
                     aggregation="sum",
                     percentage_scale=None,
                     percentage_approval="pending"):

        catalog = deepcopy(get_catalog())

        catalog["metrics"]["semantic_test_metric"] = {
            "description": "Integration test metric",
            "aggregation": aggregation,
            "table": "orders",
            "column": column,
        }

        catalog["tables"]["orders"].setdefault(
            "semantic_profiles", {}
        )[column] = {
            "role": role,
            "percentage_scale": percentage_scale,
            "field_approval": {
                "role": role_approval,
                "percentage_scale": percentage_approval,
            },
        }

        return catalog

    def base_plan(self):
        return {
            "metrics": ["semantic_test_metric"],
            "filters": [],
            "dimensions": [],
            "periods": [],
            "order_by": [],
            "limit": None,
        }

    def test_compiler_rejects_approved_id_aggregation(self):
        catalog = self.make_catalog(
            column="order_id",
            role="id",
            role_approval="approved",
        )

        with self.assertRaisesRegex(ValueError, "not as a measure"):
            compile_query_plan(self.base_plan(), catalog=catalog)

    def test_compiler_rejects_approved_percentage_sum(self):
        catalog = self.make_catalog(
            column="revenue",
            role="measure",
            role_approval="approved",
            percentage_scale="0-100",
            percentage_approval="approved",
        )

        with self.assertRaisesRegex(
            ValueError, "cannot sum a percentage"
        ):
            compile_query_plan(self.base_plan(), catalog=catalog)

    def test_compiler_allows_pending_semantics(self):
        catalog = self.make_catalog(
            column="revenue",
            role="id",
            role_approval="pending",
        )

        sql, params = compile_query_plan(
            self.base_plan(),
            catalog=catalog,
        )

        self.assertIn("SUM(", sql)

    def test_compiler_allows_approved_measure(self):
        catalog = self.make_catalog(
            column="revenue",
            role="measure",
            role_approval="approved",
        )

        sql, params = compile_query_plan(
            self.base_plan(),
            catalog=catalog,
        )

        self.assertIn("SUM(", sql)

class TestCatalogEntityCountCompilation(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from catalog.catalog_loader import load_catalog
        cls.catalog = load_catalog("catalog/hr_analytics.json")

    def _plan(self, metric, dimensions=None, having=None):
        return {
            "query_type": "aggregation",
            "metrics": [metric],
            "filters": [],
            "dimensions": dimensions or [],
            "periods": [],
            "order_by": [],
            "limit": None,
            **({"having": having} if having else {}),
        }

    def test_ungrouped_department_count_uses_catalog_primary_key(self):
        sql, params = compile_query_plan(
            self._plan("count_departments"), catalog=self.catalog
        )
        self.assertIn("COUNT(DISTINCT", sql)
        self.assertIn("department_id", sql)
        self.assertNotIn("GROUP BY", sql)

    def test_review_count_groups_and_applies_threshold(self):
        sql, params = compile_query_plan(
            self._plan(
                "review_count",
                dimensions=["employee_id"],
                having=[{"metric": "review_count", "operator": "gt", "value": 1}],
            ),
            catalog=self.catalog,
        )
        self.assertIn("GROUP BY", sql)
        self.assertIn("HAVING review_count > ?", sql)
        self.assertEqual(params, [1])
    def test_date_filter_uses_explicit_date_column_and_its_table(self):
        plan = self._plan("review_count")

        plan["periods"] = [{
            "label": "2024",
            "start_date": "2024-01-01",
            "end_date": "2025-01-01",
            "date_column": "review_date",
        }]

        sql, params = compile_query_plan(
            plan,
            catalog=self.catalog,
        )

        review_alias = self.catalog["tables"][
            "performance_reviews"
        ]["alias"]

        self.assertIn(
            f"{review_alias}.review_date >= ?",
            sql,
        )
        self.assertIn(
            f"{review_alias}.review_date < ?",
            sql,
        )
        self.assertIn("performance_reviews", sql)
        self.assertEqual(
            params,
            ["2024-01-01", "2025-01-01"],
        )
    def test_explicit_date_column_works_without_default_date_column(self):
        catalog = deepcopy(self.catalog)
        catalog["default_settings"]["default_date_column"] = None

        plan = self._plan("review_count")
        plan["periods"] = [{
            "label": "2024",
            "start_date": "2024-01-01",
            "end_date": "2025-01-01",
            "date_column": "review_date",
        }]

        sql, params = compile_query_plan(plan, catalog=catalog)

        self.assertIn("review_date >=", sql)
        self.assertIn("review_date <", sql)
        self.assertIn("performance_reviews", sql)
        self.assertEqual(
            params,
            ["2024-01-01", "2025-01-01"],
        )
class TestMultiTableListingCompilation(unittest.TestCase):

    def test_hr_listing_selects_requested_fields_without_distinct(self):
        from catalog.catalog_loader import load_catalog
        catalog = load_catalog("catalog/hr_analytics.json")
        plan = {
            "query_type": "listing",
            "metrics": [],
            "filters": [],
            "dimensions": ["employee_id", "job_title", "department"],
            "periods": [],
            "order_by": [],
            "limit": None,
        }
        sql, params = compile_query_plan(plan, catalog=catalog)
        self.assertTrue(sql.upper().startswith("SELECT "))
        self.assertNotIn("SELECT DISTINCT", sql.upper())
        self.assertIn("employee_id", sql)
        self.assertIn("job_title", sql)
        self.assertIn("department_name", sql)
        self.assertIn("JOIN", sql.upper())


class TestAggregateThresholdCompilation(unittest.TestCase):

    def test_generic_grouped_metric_threshold_uses_having(self):
        catalog = {
            "dataset_id": "generic_accounts",
            "tables": {
                "accounts": {
                    "alias": "a",
                    "primary_key": "account_id",
                    "columns": {
                        "account_id": "integer",
                        "balance": "number",
                        "region": "string",
                    },
                },
            },
            "joins": [],
            "metrics": {
                "average_balance": {
                    "aggregation": "avg", "table": "accounts", "column": "balance",
                },
            },
            "dimensions": {
                "region": {"table": "accounts", "column": "region", "type": "string"},
            },
            "filters": {
                "balance": {
                    "table": "accounts", "column": "balance", "type": "number",
                    "operators": ["gt", "gte", "lt", "lte", "eq"],
                },
            },
            "default_settings": {
                "root_table": "accounts", "default_limit": 100,
                "max_limit": 1000, "read_only": True,
            },
        }
        plan = {
            "query_type": "aggregation",
            "metrics": ["average_balance"],
            "filters": [],
            "dimensions": ["region"],
            "periods": [],
            "order_by": [],
            "limit": None,
            "having": [{"metric": "average_balance", "operator": "gt", "value": 100000}],
        }
        sql, params = compile_query_plan(plan, catalog=catalog)
        self.assertIn("GROUP BY", sql)
        self.assertIn("HAVING average_balance > ?", sql)
        self.assertNotIn("WHERE", sql)
        self.assertEqual(params, [100000])


if __name__ == "__main__":
    unittest.main()
