import unittest

from ingestion.calculated_metrics import (
    add_calculated_metric,
    approve_calculated_metric,
)
from sql.query_plan import (
    sanitize_query_plan_filters,
    validate_query_plan,
)


class TestQueryPlanValidation(unittest.TestCase):
    def test_listing_query_preserves_requested_fields(self):
        catalog = {
            "dataset_id": "custom_dataset",
            "metrics": {},
            "dimensions": {
                "employee_id": {},
                "job_title": {},
                "department_name": {},
            },
            "filters": {},
            "date_columns": {},
        }

        question = "List employee IDs, job titles, and department names."

        plan = {
            "query_type": "listing",
            "metrics": [],
            "filters": [],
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

        self.assertEqual(result["query_type"], "listing")
        self.assertEqual(result["metrics"], [])
        self.assertEqual(
            result["dimensions"],
            ["employee_id", "job_title", "department_name"],
        )
    def test_generic_listing_filter_dimension_is_not_returned(self):
        catalog = {
            "dataset_id": "customer_test",
            "tables": {
                "customers": {
                    "primary_key": "customer_id",
                    "columns": {
                        "customer_id": "integer",
                        "membership_level": "string",
                    },
                },
            },
            "metrics": {},
            "dimensions": {
                "customer_id": {
                    "table": "customers",
                    "column": "customer_id",
                },
                "membership_level": {
                    "table": "customers",
                    "column": "membership_level",
                },
            },
            "filters": {
                "membership_level": {
                    "table": "customers",
                    "column": "membership_level",
                    "operators": ["eq"],
                    "allowed_values": ["Gold", "Silver", "Bronze"],
                },
            },
            "date_columns": {},
        }

        question = "List customers with membership level Gold."

        plan = {
            "query_type": "listing",
            "metrics": [],
            "filters": [
                {
                    "field": "membership_level",
                    "operator": "eq",
                    "value": "Gold",
                },
            ],
            "dimensions": [],
            "periods": [],
            "order_by": [],
            "limit": 100,
        }

        result = validate_query_plan(
            question,
            plan,
            catalog=catalog,
        )

        self.assertIn("customer_id", result["dimensions"])
        self.assertNotIn("membership_level", result["dimensions"])
        self.assertIn(
            {
                "field": "membership_level",
                "operator": "eq",
                "value": "Gold",
            },
            result["filters"],
        )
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
    def test_grouping_dimension_is_not_misinterpreted_as_filter_value(self):
        catalog = {
            "dataset_id": "custom_dataset",
            "metrics": {},
            "dimensions": {
                "region": {},
            },
            "filters": {
                "city": {
                    "operators": ["eq"],
                },
            },
            "date_columns": {},
        }

        question = "Show total revenue by region."

        plan = {
            "metrics": [],
            "filters": [
                {
                    "field": "city",
                    "operator": "eq",
                    "value": "region",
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

        self.assertIn("region", result["dimensions"])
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

    def test_retail_date_grouping_uses_default_date_column(self):
        from catalog.catalog_loader import load_catalog

        retail = load_catalog("catalog/sample_dataset.json")

        test_cases = [
            ("year", "year"),
            ("month", "month"),
            ("quarter", "quarter"),
        ]

        for period, expected_dimension in test_cases:
            with self.subTest(period=period):
                result = validate_query_plan(
                    f"Show completed revenue by {period}.",
                    {
                        "query_type": "aggregation",
                        "metrics": ["completed_revenue"],
                        "filters": [],
                        "dimensions": [],
                        "periods": [],
                        "order_by": [],
                        "limit": None,
                    },
                    catalog=retail,
                )

                self.assertIn(
                    expected_dimension,
                    result["dimensions"],
                )

    def test_date_grouping_uses_the_date_role_attached_to_the_requested_period(self):
        from catalog.catalog_loader import load_catalog

        catalog = load_catalog("catalog/hr_analytics.json")

        question = (
            "Show performance reviews by year "
            "for employees hired in 2024."
        )

        plan = {
            "query_type": "aggregation",
            "metrics": ["review_count"],
            "filters": [],
            "dimensions": [],
            "periods": [],
            "order_by": [],
            "limit": None
        }

        result = validate_query_plan(
            question,
            plan,
            catalog=catalog
        )

        self.assertIn("review_year", result["dimensions"])
        self.assertNotIn("hire_year", result["dimensions"])

    def test_each_date_request_groups_by_raw_date_dimension(self):
        from catalog.catalog_loader import load_catalog

        catalog = load_catalog(
            "evaluation/replay/catalogs/branch_loan.json"
        )

        # Provide the raw-date metadata expected from the updated adapter.
        catalog["dimensions"]["loan_date"] = {
            "table": "loans",
            "column": "loan_date",
            "type": "date",
        }

        catalog["date_columns"] = {
            "loans_loan_date": {
                "table": "loans",
                "column": "loan_date",
                "keywords": ["loan date", "date"],
            },
        }

        question = "Show the number of loans recorded on each date."

        plan = {
            "query_type": "aggregation",
            "metrics": [],
            "filters": [],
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

        self.assertIn("loan_date", result["dimensions"])
        self.assertNotIn("loan_date_year", result["dimensions"])
        self.assertNotIn("loan_date_month", result["dimensions"])
        self.assertNotIn("loan_date_quarter", result["dimensions"])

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
    def test_approved_calculated_metric_is_selected(self):
        approved_measure = {
            "role": "measure",
            "field_approval": {
                "role": "approved",
            },
        }

        catalog = {
            "dataset_id": "custom_dataset",
            "tables": {
                "orders": {
                    "alias": "o1",
                    "columns": {
                        "revenue": "number",
                    },
                    "semantic_profiles": {
                        "revenue": approved_measure,
                    },
                },
            },
            "metrics": {},
            "dimensions": {
                "region": {
                    "table": "orders",
                    "column": "region",
                },
            },
            "filters": {},
            "date_columns": {},
        }

        add_calculated_metric(
            catalog=catalog,
            metric_name="total_revenue_check",
            table_name="orders",
            expression="revenue",
            aggregation="sum",
        )

        approve_calculated_metric(
            catalog,
            "total_revenue_check",
        )

        question = "Show total revenue by region."

        plan = {
            "metrics": [],
            "filters": [],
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

        self.assertIn("total_revenue_check", result["metrics"])
        self.assertIn("region", result["dimensions"])

    def _filter_test_catalog(self):
        return {
            "dataset_id": "custom_dataset",
            "tables": {
                "employees": {
                    "primary_key": "employee_id",
                    "columns": {
                        "employee_id": "integer",
                        "employment_status": "string",
                        "department_name": "string",
                        "salary": "number",
                    },
                },
            },
            "metrics": {
                "employees_count": {
                    "aggregation": "count",
                    "table": "employees",
                    "column": "employee_id",
                },
            },
            "dimensions": {
                "employee_id": {
                    "table": "employees",
                    "column": "employee_id",
                },
                "employment_status": {
                    "table": "employees",
                    "column": "employment_status",
                },
                "department_name": {
                    "table": "employees",
                    "column": "department_name",
                },
            },
            "filters": {
                "employment_status": {
                    "table": "employees",
                    "column": "employment_status",
                    "operators": ["eq"],
                    "allowed_values": ["Active", "Terminated"],
                },
                "department_name": {
                    "table": "employees",
                    "column": "department_name",
                    "operators": ["eq"],
                    "allowed_values": ["Engineering", "Finance", "Sales"],
                },
                "salary": {
                    "table": "employees",
                    "column": "salary",
                    "type": "number",
                    "operators": ["eq", "gt", "gte", "lt", "lte"],
                },
            },
            "date_columns": {},
        }

    def _empty_plan(self, query_type="listing"):
        return {
            "query_type": query_type,
            "metrics": [],
            "filters": [],
            "dimensions": [],
            "periods": [],
            "order_by": [],
            "limit": 100,
        }

    def test_sanitiser_drops_unmentioned_model_generated_filter(self):
        catalog = self._filter_test_catalog()
        plan = self._empty_plan()
        plan["filters"] = [{
            "field": "employment_status", "operator": "eq", "value": "Active",
        }]

        result = sanitize_query_plan_filters(
            "Show workforce by employment status.", plan, catalog=catalog
        )

        self.assertEqual(result["filters"], [])
        self.assertEqual(len(plan["filters"]), 1)

    def test_sanitiser_drops_ranking_word_as_categorical_filter(self):
        catalog = self._filter_test_catalog()
        plan = self._empty_plan("aggregation")
        plan["dimensions"] = ["department_name"]
        plan["filters"] = [{
            "field": "department_name", "operator": "eq", "value": "highest",
        }]

        result = sanitize_query_plan_filters(
            "Which departments have the highest average salaries?",
            plan,
            catalog=catalog,
        )

        self.assertEqual(result["filters"], [])

    def test_sanitiser_drops_catalog_identifier_as_filter_value(self):
        catalog = self._filter_test_catalog()
        plan = self._empty_plan()
        plan["filters"] = [{
            "field": "department_name", "operator": "eq", "value": "department_name",
        }]

        result = sanitize_query_plan_filters(
            "Show employees by department.", plan, catalog=catalog
        )

        self.assertEqual(result["filters"], [])

    def test_sanitiser_preserves_explicit_valid_categorical_filter(self):
        catalog = self._filter_test_catalog()
        plan = self._empty_plan()
        plan["filters"] = [{
            "field": "department_name", "operator": "eq", "value": "Engineering",
        }]

        result = sanitize_query_plan_filters(
            "Show employees in Engineering.", plan, catalog=catalog
        )

        self.assertEqual(result["filters"], plan["filters"])

    def test_sanitiser_leaves_numeric_filters_unchanged(self):
        catalog = self._filter_test_catalog()
        plan = self._empty_plan()
        plan["filters"] = [{
            "field": "salary", "operator": "gt", "value": "100000",
        }]

        result = sanitize_query_plan_filters(
            "List employees earning more than 100000.", plan, catalog=catalog
        )

        self.assertEqual(result["filters"], plan["filters"])
    def test_sanitiser_drops_unrequested_malformed_numeric_filter(self):
        catalog = self._filter_test_catalog()
        plan = self._empty_plan()
        plan["filters"] = [{
            "field": "salary",
            "operator": "gt",
            "value": ">= 1000",
        }]

        result = sanitize_query_plan_filters(
            "What was the average salary for Engineering in 2025?",
            plan,
            catalog=catalog,
        )

        self.assertEqual(result["filters"], [])
    def test_sanitiser_preserves_explicit_unsupported_value_for_validator(self):
        catalog = self._filter_test_catalog()
        plan = self._empty_plan()
        plan["filters"] = [{
            "field": "department_name", "operator": "eq", "value": "Atlantis",
        }]

        result = sanitize_query_plan_filters(
            "Show employees in Atlantis.", plan, catalog=catalog
        )

        self.assertEqual(result["filters"], plan["filters"])
        with self.assertRaisesRegex(ValueError, "invalid categorical value"):
            validate_query_plan(
                "Show employees in Atlantis.", result, catalog=catalog
            )

    def test_listing_recovers_omitted_filter(self):
        catalog = self._filter_test_catalog()

        result = validate_query_plan(
            "List active employees.",
            self._empty_plan(),
            catalog=catalog,
        )

        self.assertIn(
            {
                "field": "employment_status",
                "operator": "eq",
                "value": "Active",
            },
            result["filters"],
        )
        self.assertIn("employee_id", result["dimensions"])

    def test_listing_recovers_multiple_filters(self):
        catalog = self._filter_test_catalog()

        result = validate_query_plan(
            "List active employees in Engineering.",
            self._empty_plan(),
            catalog=catalog,
        )

        recovered_filters = {
            (item["field"], item["value"])
            for item in result["filters"]
        }

        self.assertIn(
            ("employment_status", "Active"),
            recovered_filters,
        )
        self.assertIn(
            ("department_name", "Engineering"),
            recovered_filters,
        )

    def test_count_recovers_omitted_filter(self):
        catalog = self._filter_test_catalog()
        plan = self._empty_plan("aggregation")

        result = validate_query_plan(
            "How many employees are active?",
            plan,
            catalog=catalog,
        )

        self.assertIn("employees_count", result["metrics"])
        self.assertIn(
            {
                "field": "employment_status",
                "operator": "eq",
                "value": "Active",
            },
            result["filters"],
        )
    def test_count_comparing_categories_groups_instead_of_filtering(self):
        catalog = self._filter_test_catalog()

        plan = self._empty_plan("aggregation")
        plan["filters"] = [
            {
                "field": "employment_status",
                "operator": "eq",
                "value": "Active",
            },
            {
                "field": "employment_status",
                "operator": "eq",
                "value": "Terminated",
            },
        ]

        result = validate_query_plan(
            "Show how many employees are active and terminated.",
            plan,
            catalog=catalog,
        )

        self.assertIn("employment_status", result["dimensions"])
        self.assertEqual(result["filters"], [])
    def test_unjustified_model_having_is_discarded(self):
        catalog = self._filter_test_catalog()

        plan = self._empty_plan("aggregation")
        plan["metrics"] = ["employees_count"]
        plan["having"] = [{
            "metric": "employees_count",
            "operator": "gt",
            "value": 100000,
        }]

        result = validate_query_plan(
            "How many employees earn more than 100000?",
            plan,
            catalog=catalog,
        )

        self.assertEqual(result["having"], [])
        self.assertIn(
            {
                "field": "salary",
                "operator": "gt",
                "value": "100000",
            },
            result["filters"],
        )
    def test_listing_recovers_numeric_greater_than_filter(self):
        catalog = self._filter_test_catalog()

        result = validate_query_plan(
            "List employees earning more than 100000.",
            self._empty_plan(),
            catalog=catalog,
        )

        self.assertIn(
            {
                "field": "salary",
                "operator": "gt",
                "value": "100000",
            },
            result["filters"],
        )

    def test_listing_recovers_numeric_less_than_filter(self):
        catalog = self._filter_test_catalog()

        result = validate_query_plan(
            "List employees with salary below 80000.",
            self._empty_plan(),
            catalog=catalog,
        )

        self.assertIn(
            {
                "field": "salary",
                "operator": "lt",
                "value": "80000",
            },
            result["filters"],
        )

    def test_listing_recovers_numeric_greater_than_or_equal_filter(self):
        catalog = self._filter_test_catalog()

        result = validate_query_plan(
            "List employees with salary at least 120000.",
            self._empty_plan(),
            catalog=catalog,
        )

        self.assertIn(
            {
                "field": "salary",
                "operator": "gte",
                "value": "120000",
            },
            result["filters"],
        )

    def test_listing_recovers_numeric_equal_filter(self):
        catalog = self._filter_test_catalog()

        result = validate_query_plan(
            "List employees with salary exactly 90000.",
            self._empty_plan(),
            catalog=catalog,
        )

        self.assertIn(
            {
                "field": "salary",
                "operator": "eq",
                "value": "90000",
            },
            result["filters"],
        )
    def test_listing_recovers_numeric_range_filter(self):
        catalog = self._filter_test_catalog()

        result = validate_query_plan(
            "List employees with salary between 50000 and 100000.",
            self._empty_plan(),
            catalog=catalog,
        )

        self.assertIn(
            {
                "field": "salary",
                "operator": "gte",
                "value": "50000",
            },
            result["filters"],
        )

        self.assertIn(
            {
                "field": "salary",
                "operator": "lte",
                "value": "100000",
            },
            result["filters"],
        )

    def _metric_matching_catalog(self):
        return {
            "dataset_id": "metric_matching_test",
            "tables": {},
            "metrics": {
                "completed_revenue": {
                    "aggregation": "sum",
                    "table": "orders",
                    "column": "revenue",
                },
                "sales_quantity_sum": {
                    "description": "SUM of quantity in the sales table",
                    "aggregation": "sum",
                    "table": "sales",
                    "column": "quantity",
                },
                "products_count": {
                    "description": "Number of distinct records in the products table",
                    "aggregation": "count_distinct",
                    "table": "products",
                    "column": "product_id",
                },
                "sales_count": {
                    "description": "Number of distinct records in the sales table",
                    "aggregation": "count_distinct",
                    "table": "sales",
                    "column": "sale_id",
                },
                "completed_orders": {
                    "aggregation": "count_distinct",
                    "table": "orders",
                    "column": "order_id",
                },
                "total_orders": {
                    "aggregation": "count_distinct",
                    "table": "orders",
                    "column": "order_id",
                },
                "customer_count": {
                    "aggregation": "count_distinct",
                    "table": "customers",
                    "column": "customer_id",
                },
                "average_order_value": {
                    "calculation": "ratio",
                    "numerator": "completed_revenue",
                    "denominator": "completed_orders",
                },
                "orders_per_customer": {
                    "calculation": "ratio",
                    "numerator": "total_orders",
                    "denominator": "customer_count",
                },
            },
            "dimensions": {},
            "filters": {},
            "date_columns": {},
        }

    def test_average_order_value_does_not_select_unrelated_order_metric(self):
        catalog = self._metric_matching_catalog()

        result = validate_query_plan(
            "Show average order value.",
            {
                "query_type": "aggregation",
                "metrics": [],
                "filters": [],
                "dimensions": [],
                "periods": [],
                "order_by": [],
                "limit": None,
            },
            catalog=catalog,
        )

        self.assertEqual(result["metrics"], ["average_order_value"])
    def test_total_quantity_selects_sum_metric_not_unrelated_counts(self):
        catalog = self._metric_matching_catalog()

        result = validate_query_plan(
            "What is the total quantity of products sold?",
            {
                "query_type": "aggregation",
                "metrics": [
                    "products_count",
                    "sales_count",
                    "sales_quantity_sum",
                ],
                "filters": [],
                "dimensions": [],
                "periods": [],
                "order_by": [],
                "limit": None,
            },
            catalog=catalog,
        )

        self.assertEqual(result["metrics"], ["sales_quantity_sum"])
    def test_explicit_multiple_numeric_metrics_are_preserved(self):
        catalog = self._metric_matching_catalog()

        result = validate_query_plan(
            "What are the total revenue and total quantity?",
            {
                "query_type": "aggregation",
                "metrics": ["completed_revenue", "sales_quantity_sum"],
                "filters": [],
                "dimensions": [],
                "periods": [],
                "order_by": [],
                "limit": None,
            },
            catalog=catalog,
        )

        self.assertEqual(
            set(result["metrics"]),
            {"completed_revenue", "sales_quantity_sum"},
        )
    def test_department_count_recovers_catalog_entity_metric(self):
        from catalog.catalog_loader import load_catalog
        catalog = load_catalog("catalog/hr_analytics.json")
        result = validate_query_plan(
            "How many departments does the company have?",
            {
                "query_type": "aggregation", "metrics": [], "filters": [],
                "dimensions": [], "periods": [], "order_by": [], "limit": None,
            },
            catalog=catalog,
        )
        self.assertEqual(result["metrics"], ["count_departments"])
        self.assertEqual(result["dimensions"], [])

    def test_related_entity_count_capability_uses_foreign_key(self):
        from catalog.catalog_loader import load_catalog
        from sql.query_plan import _with_entity_count_capabilities

        catalog = load_catalog("catalog/hr_analytics.json")
        result = _with_entity_count_capabilities(catalog)

        related_metric = result["metrics"].get(
            "count_employees_in_performance_reviews"
        )

        self.assertIsNotNone(related_metric)
        self.assertEqual(
            related_metric["aggregation"],
            "count_distinct",
        )
        self.assertEqual(
            related_metric["table"],
            "performance_reviews",
        )
        self.assertEqual(
            related_metric["column"],
            "employee_id",
        )

    def test_related_entity_count_is_selected_for_reviewed_employees(self):
        from catalog.catalog_loader import load_catalog

        catalog = load_catalog("catalog/hr_analytics.json")

        result = validate_query_plan(
            "How many distinct employees received at least one performance review in each department?",
            {
                "query_type": "aggregation",
                "metrics": ["employee_count", "termination_count"],
                "filters": [],
                "dimensions": ["department", "employee_id"],
                "periods": [
                    {
                        "label": "year",
                        "start_date": "2020-01-01",
                        "end_date": "2020-12-31",
                    }
                ],
                "order_by": [
                    {"field": "department", "direction": "ASC"}
                ],
                "limit": None,
            },
            catalog=catalog,
        )

        self.assertEqual(
            result["metrics"],
            ["count_employees_in_performance_reviews"],
        )
        self.assertIn("department", result["dimensions"])

    def test_hr_multi_table_listing_keeps_each_requested_field(self):
        from catalog.catalog_loader import load_catalog
        catalog = load_catalog("catalog/hr_analytics.json")
        result = validate_query_plan(
            "List employee IDs, their job titles, and department names.",
            {
                "query_type": "listing", "metrics": [], "filters": [],
                "dimensions": [], "periods": [], "order_by": [], "limit": None,
            },
            catalog=catalog,
        )
        self.assertEqual(result["query_type"], "listing")
        self.assertEqual(
            result["dimensions"],
            ["employee_id", "job_title", "department"],
        )
    def test_listing_preserves_reverse_requested_column_order(self):
        catalog = {
            "dataset_id": "custom_dataset",
            "metrics": {},
            "dimensions": {
                "employee_id": {},
                "job_title": {},
                "department_name": {},
            },
            "filters": {},
            "date_columns": {},
        }

        question = "List department names, job titles, and employee IDs."

        plan = {
            "query_type": "listing",
            "metrics": [],
            "filters": [],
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

        self.assertEqual(
            result["dimensions"],
            ["department_name", "job_title", "employee_id"],
        )
    def test_reviews_per_employee_recovers_grouped_count_and_threshold(self):
        from catalog.catalog_loader import load_catalog
        catalog = load_catalog("catalog/hr_analytics.json")
        result = validate_query_plan(
            "Which employees have received more than one performance review?",
            {
                "query_type": "aggregation", "metrics": [], "filters": [],
                "dimensions": [], "periods": [], "order_by": [], "limit": None,
            },
            catalog=catalog,
        )
        self.assertEqual(result["metrics"], ["review_count"])
        self.assertIn("employee_id", result["dimensions"])
        self.assertEqual(result["having"], [{
            "metric": "review_count", "operator": "gt", "value": 1,
        }])

    def test_explicit_distinct_dimension_request_is_detected(self):
        catalog = {
            "dataset_id": "generic_test",
            "tables": {
                "locations": {
                    "columns": {
                        "location_id": "integer",
                        "municipality": "string",
                    },
                },
            },
            "metrics": {
                "location_count": {
                    "aggregation": "count_distinct",
                    "table": "locations",
                    "column": "location_id",
                },
            },
            "dimensions": {
                "location_id": {
                    "table": "locations",
                    "column": "location_id",
                },
                "municipality": {
                    "table": "locations",
                    "column": "municipality",
                },
            },
            "filters": {},
            "date_columns": {},
        }

        result = validate_query_plan(
            "How many different municipalities have locations?",
            {
                "query_type": "aggregation",
                "metrics": ["location_count"],
                "filters": [],
                "dimensions": [],
                "periods": [],
                "order_by": [],
                "limit": None,
            },
            catalog=catalog,
        )

        self.assertEqual(
            result["distinct_dimensions"],
            ["municipality"],
        )
        self.assertEqual(result["metrics"], [])
        self.assertNotIn("municipality", result["dimensions"])

    def test_ordinary_count_does_not_become_distinct_dimension(self):
        catalog = {
            "dataset_id": "generic_test",
            "tables": {
                "locations": {
                    "columns": {
                        "location_id": "integer",
                    },
                },
            },
            "metrics": {
                "location_count": {
                    "aggregation": "count_distinct",
                    "table": "locations",
                    "column": "location_id",
                },
            },
            "dimensions": {
                "location_id": {
                    "table": "locations",
                    "column": "location_id",
                },
            },
            "filters": {},
            "date_columns": {},
        }

        result = validate_query_plan(
            "How many locations are there?",
            {
                "query_type": "aggregation",
                "metrics": ["location_count"],
                "filters": [],
                "dimensions": [],
                "periods": [],
                "order_by": [],
                "limit": None,
            },
            catalog=catalog,
        )

        self.assertEqual(result["distinct_dimensions"], [])
        self.assertEqual(result["metrics"], ["location_count"])
    def test_distinct_dimension_preserves_requested_grouping(self):
        catalog = {
            "dataset_id": "generic_test",
            "tables": {
                "customers": {
                    "columns": {
                        "customer_id": "integer",
                        "region": "string",
                    },
                },
            },
            "metrics": {
                "customer_count": {
                    "aggregation": "count_distinct",
                    "table": "customers",
                    "column": "customer_id",
                },
            },
            "dimensions": {
                "customer_id": {
                    "table": "customers",
                    "column": "customer_id",
                    "aliases": ["customer", "customers"],
                },
                "region": {
                    "table": "customers",
                    "column": "region",
                },
            },
            "filters": {},
            "date_columns": {},
        }

        result = validate_query_plan(
            "How many different customers are there by region?",
            {
                "query_type": "aggregation",
                "metrics": ["customer_count"],
                "filters": [],
                "dimensions": [],
                "periods": [],
                "order_by": [],
                "limit": None,
            },
            catalog=catalog,
        )

        self.assertEqual(result["distinct_dimensions"], ["customer_id"])
        self.assertEqual(result["dimensions"], ["region"])
        self.assertEqual(result["metrics"], [])
class TestGroupedNumericMetricPlanning(unittest.TestCase):
    def setUp(self):
        self.catalog = {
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
                    "aggregation": "avg",
                    "table": "accounts",
                    "column": "balance",
                },
            },
            "dimensions": {
                "region": {
                    "table": "accounts",
                    "column": "region",
                    "type": "string",
                },
            },
            "filters": {
                "balance": {
                    "table": "accounts",
                    "column": "balance",
                    "type": "number",
                    "operators": ["gt", "gte", "lt", "lte", "eq"],
                },
            },
            "default_settings": {
                "root_table": "accounts",
                "default_limit": 100,
                "max_limit": 1000,
                "read_only": True,
            },
        }

    def _plan(self, question):
        return validate_query_plan(
            question,
            {
                "query_type": "aggregation", "metrics": [], "filters": [],
                "dimensions": [], "periods": [], "order_by": [], "limit": None,
            },
            catalog=self.catalog,
        )

    def test_grouped_average_preserves_requested_dimension(self):
        result = self._plan("What is the average balance in each region?")
        self.assertEqual(result["metrics"], ["average_balance"])
        self.assertEqual(result["dimensions"], ["region"])
        self.assertEqual(result["filters"], [])

    def test_hr_grouped_salary_average_preserves_department(self):
        from catalog.catalog_loader import load_catalog
        hr = load_catalog("catalog/hr_analytics.json")
        result = validate_query_plan(
            "What is the average salary in each department?",
            {
                "query_type": "aggregation", "metrics": [], "filters": [],
                "dimensions": [], "periods": [], "order_by": [], "limit": None,
            },
            catalog=hr,
        )
        self.assertEqual(result["metrics"], ["average_salary"])
        self.assertEqual(result["dimensions"], ["department"])

        def test_hr_average_salary_metric_is_selected(self):
            from catalog.catalog_loader import load_catalog

        hr = load_catalog("catalog/hr_analytics.json")
        result = validate_query_plan(
            "What is the average salary?",
            {
                "query_type": "aggregation",
                "metrics": [],
                "filters": [],
                "dimensions": [],
                "periods": [],
                "order_by": [],
                "limit": None,
            },
            catalog=hr,
        )

        self.assertEqual(result["metrics"], ["average_salary"])

    def test_hr_total_salary_expenditure_metric_is_selected(self):
        from catalog.catalog_loader import load_catalog

        hr = load_catalog("catalog/hr_analytics.json")
        result = validate_query_plan(
            "What is the total salary expenditure?",
            {
                "query_type": "aggregation",
                "metrics": [],
                "filters": [],
                "dimensions": [],
                "periods": [],
                "order_by": [],
                "limit": None,
            },
            catalog=hr,
        )

        self.assertEqual(result["metrics"], ["salary_expenditure"])

    def test_hr_average_attendance_rate_metric_is_selected(self):
        from catalog.catalog_loader import load_catalog

        hr = load_catalog("catalog/hr_analytics.json")
        result = validate_query_plan(
            "What is the average attendance rate?",
            {
                "query_type": "aggregation",
                "metrics": [],
                "filters": [],
                "dimensions": [],
                "periods": [],
                "order_by": [],
                "limit": None,
            },
            catalog=hr,
        )

        self.assertEqual(result["metrics"], ["average_attendance_rate"])

    def test_hr_department_average_threshold_uses_having(self):
        from catalog.catalog_loader import load_catalog
        hr = load_catalog("catalog/hr_analytics.json")
        result = validate_query_plan(
            "Which departments have an average salary greater than 100000?",
            {
                "query_type": "aggregation", "metrics": [], "filters": [],
                "dimensions": [], "periods": [], "order_by": [], "limit": None,
            },
            catalog=hr,
        )
        self.assertEqual(result["metrics"], ["average_salary"])
        self.assertEqual(result["dimensions"], ["department"])
        self.assertEqual(result["filters"], [])
        self.assertEqual(result["having"], [{
            "metric": "average_salary", "operator": "gt", "value": 100000.0,
        }])
    def test_hr_general_status_breakdown_ignores_conditional_count_fallback(self):
        from catalog.catalog_loader import load_catalog

        hr = load_catalog("catalog/hr_analytics.json")
        result = validate_query_plan(
            "Can you break down our workforce by employment status?",
            {
                "query_type": "aggregation",
                "metrics": ["termination_count"],
                "filters": [],
                "dimensions": ["employment_status"],
                "periods": [],
                "order_by": [],
                "limit": None,
            },
            catalog=hr,
        )

        self.assertEqual(result["metrics"], ["employee_count"])
        self.assertEqual(result["dimensions"], ["employment_status"])
        self.assertEqual(result["filters"], [])
    def test_hr_status_comparison_uses_unconditioned_employee_count(self):
        from catalog.catalog_loader import load_catalog
        from sql.plan_compiler import compile_query_plan
        hr = load_catalog("catalog/hr_analytics.json")
        result = validate_query_plan(
            "How many employees are active and how many are terminated?",
            {
                "query_type": "aggregation",
                "metrics": ["termination_count"],
                "filters": [
                    {"field": "employment_status", "operator": "eq", "value": "Active"},
                    {"field": "employment_status", "operator": "eq", "value": "Terminated"},
                ],
                "dimensions": ["employment_status"],
                "periods": [], "order_by": [], "limit": None,
            },
            catalog=hr,
        )

        self.assertEqual(result["metrics"], ["employee_count"])
        self.assertEqual(result["dimensions"], ["employment_status"])
        self.assertEqual(result["filters"], [])
        self.assertEqual(result["having"], [])
        sql, _ = compile_query_plan(result, catalog=hr)
        self.assertIn("COUNT(DISTINCT e.employee_id) AS employee_count", sql)
        self.assertIn("GROUP BY e.employment_status", sql)
        self.assertNotIn("HAVING", sql)

    def test_hr_raw_salary_threshold_does_not_become_count_having(self):
        from catalog.catalog_loader import load_catalog
        from sql.plan_compiler import compile_query_plan
        hr = load_catalog("catalog/hr_analytics.json")
        result = validate_query_plan(
            "How many employees earn more than 100000?",
            {
                "query_type": "aggregation", "metrics": ["employee_count"],
                "filters": [{"field": "salary", "operator": "gt", "value": "100000"}],
                "dimensions": [], "periods": [], "order_by": [], "limit": None,
            },
            catalog=hr,
        )

        self.assertEqual(result["metrics"], ["employee_count"])
        self.assertEqual(result["filters"], [{
            "field": "salary", "operator": "gt", "value": "100000",
        }])
        self.assertEqual(result["having"], [])
        sql, params = compile_query_plan(result, catalog=hr)
        self.assertIn("WHERE e.salary > ?", sql)
        self.assertNotIn("HAVING", sql)
        self.assertIn(100000.0, params)

    def test_manager_identifier_group_excludes_nulls_without_limit(self):
        from catalog.catalog_loader import load_catalog
        from sql.plan_compiler import compile_query_plan
        hr = load_catalog("catalog/hr_analytics.json")
        result = validate_query_plan(
            "Which manager IDs have the most direct reports, and how many employees report to each?",
            {
                "query_type": "aggregation", "metrics": ["employee_count"],
                "filters": [], "dimensions": ["manager"], "periods": [],
                "order_by": [{"field": "employee_count", "direction": "DESC"}],
                "limit": None,
            },
            catalog=hr,
        )

        self.assertEqual(result["metrics"], ["employee_count"])
        self.assertEqual(result["dimensions"], ["manager"])
        self.assertEqual(result["non_null_dimensions"], ["manager"])
        self.assertIsNone(result["limit"])
        sql, _ = compile_query_plan(result, catalog=hr)
        self.assertIn("WHERE e.manager_id IS NOT NULL", sql)
        self.assertIn("GROUP BY e.manager_id", sql)
        self.assertNotRegex(sql, r"\bLIMIT\s+1\s*$")

    def test_most_common_values_creates_frequency_ranking(self):
        from catalog.catalog_loader import load_catalog
        from sql.plan_compiler import compile_query_plan

        hr = load_catalog("catalog/hr_analytics.json")

        result = validate_query_plan(
            "What are our ten most common job titles?",
            {
                "query_type": "listing",
                "metrics": [],
                "filters": [],
                "dimensions": [],
                "periods": [],
                "order_by": [],
                "limit": None,
            },
            catalog=hr,
        )

        self.assertEqual(result["query_type"], "aggregation")
        self.assertEqual(result["metrics"], ["employee_count"])
        self.assertEqual(result["dimensions"], ["job_title"])
        self.assertEqual(
            result["order_by"],
            [{"field": "employee_count", "direction": "DESC"}],
        )
        self.assertEqual(result["limit"], 10)

        sql, _ = compile_query_plan(result, catalog=hr)

        self.assertIn("GROUP BY", sql)
        self.assertIn("ORDER BY", sql)
        self.assertIn("LIMIT 10", sql)

    def test_highest_grouped_average_includes_supporting_entity_count(self):
        from catalog.catalog_loader import load_catalog
        from sql.plan_compiler import compile_query_plan

        hr = load_catalog("catalog/hr_analytics.json")
        result = validate_query_plan(
            "Which departments have the highest average salaries?",
            {
                "query_type": "aggregation",
                "metrics": [],
                "filters": [],
                "dimensions": [],
                "periods": [],
                "order_by": [],
                "limit": None,
            },
            catalog=hr,
        )

        self.assertEqual(
            result["metrics"],
            ["average_salary", "employee_count"],
        )
        self.assertEqual(result["dimensions"], ["department"])
        self.assertEqual(result["order_by"], [{
            "field": "average_salary",
            "direction": "DESC",
        }])

        sql, _ = compile_query_plan(result, catalog=hr)
        self.assertIn("AVG(e.salary)", sql)
        self.assertIn("COUNT(DISTINCT e.employee_id)", sql)
        self.assertIn("GROUP BY d.department_name", sql)

    def test_highest_inclusive_department_metric_ranks_one_department(self):
        from catalog.catalog_loader import load_catalog
        from sql.plan_compiler import compile_query_plan
        hr = load_catalog("catalog/hr_analytics.json")
        result = validate_query_plan(
            "Which department has the highest total salary expenditure across all employees, including terminated employees?",
            {
                "query_type": "aggregation", "metrics": ["termination_count"],
                "filters": [{
                    "field": "employment_status", "operator": "eq",
                    "value": "Terminated",
                }],
                "dimensions": ["department"], "periods": [],
                "order_by": [{"field": "termination_count", "direction": "DESC"}],
                "limit": None,
            },
            catalog=hr,
        )

        self.assertEqual(result["metrics"], ["salary_expenditure"])
        self.assertEqual(result["dimensions"], ["department"])
        self.assertEqual(result["filters"], [])
        self.assertEqual(result["order_by"], [{
            "field": "salary_expenditure", "direction": "DESC",
        }])
        self.assertEqual(result["limit"], 1)
        sql, _ = compile_query_plan(result, catalog=hr)
        self.assertIn("SUM(e.salary) AS salary_expenditure", sql)
        self.assertIn("GROUP BY d.department_name", sql)
        self.assertIn("ORDER BY SUM(e.salary) DESC", sql)
        self.assertIn("LIMIT 1", sql)
        self.assertNotIn("employment_status", sql)

    def test_aggregate_threshold_becomes_having_not_raw_filter(self):
        result = self._plan(
            "Which regions have an average balance greater than 100000?"
        )
        self.assertEqual(result["metrics"], ["average_balance"])
        self.assertEqual(result["dimensions"], ["region"])
        self.assertEqual(result["filters"], [])
        self.assertEqual(result["having"], [{
            "metric": "average_balance", "operator": "gt", "value": 100000.0,
        }])

    def test_raw_balance_threshold_remains_a_filter_for_listing(self):
        result = validate_query_plan(
            "List accounts with balance greater than 100000.",
            {
                "query_type": "listing", "metrics": [], "filters": [],
                "dimensions": [], "periods": [], "order_by": [], "limit": None,
            },
            catalog=self.catalog,
        )
        self.assertEqual(result["filters"], [{
            "field": "balance", "operator": "gt", "value": "100000",
        }])


class TestGroupingPlaceholderFilterValidation(unittest.TestCase):

    def _empty_plan(self, metric=None, filters=None):
        return {
            "query_type": "aggregation",
            "metrics": [metric] if metric else [],
            "filters": filters or [],
            "dimensions": [],
            "periods": [],
            "order_by": [],
            "limit": None,
        }

    def test_hr_employee_count_discards_department_id_placeholder(self):
        from catalog.catalog_loader import load_catalog
        result = validate_query_plan(
            "How many employees belong to each department?",
            self._empty_plan(filters=[{
                "field": "department", "operator": "eq", "value": "department_id",
            }]),
            catalog=load_catalog("catalog/hr_analytics.json"),
        )
        self.assertIn("department", result["dimensions"])
        self.assertEqual(result["filters"], [])

    def test_hr_salary_average_discards_department_name_placeholder(self):
        from catalog.catalog_loader import load_catalog
        result = validate_query_plan(
            "What is the average salary in each department?",
            self._empty_plan(filters=[{
                "field": "department", "operator": "eq", "value": "department_name",
            }]),
            catalog=load_catalog("catalog/hr_analytics.json"),
        )
        self.assertIn("department", result["dimensions"])
        self.assertEqual(result["metrics"], ["average_salary"])
        self.assertEqual(result["filters"], [])

    def test_generic_dimension_physical_column_placeholder_is_discarded(self):
        catalog = {
            "tables": {
                "accounts": {
                    "alias": "a",
                    "primary_key": "account_id",
                    "columns": {
                        "account_id": "integer",
                        "balance": "number",
                        "sales_region_name": "string",
                        "sales_region_id": "integer",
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
                "sales_region": {
                    "table": "accounts", "column": "sales_region_name", "type": "string",
                },
            },
            "filters": {
                "sales_region": {
                    "table": "accounts", "column": "sales_region_name",
                    "type": "string", "operators": ["eq"],
                    "allowed_values": ["East"],
                },
            },
            "default_settings": {
                "root_table": "accounts", "default_limit": 100,
                "max_limit": 1000, "read_only": True,
            },
        }
        result = validate_query_plan(
            "What is the average balance in each sales region?",
            self._empty_plan(filters=[{
                "field": "sales_region", "operator": "eq", "value": "sales_region_id",
            }]),
            catalog=catalog,
        )
        self.assertIn("sales_region", result["dimensions"])
        self.assertEqual(result["filters"], [])

    def test_genuine_requested_group_filter_is_preserved(self):
        catalog = {
            "tables": {
                "accounts": {
                    "alias": "a", "primary_key": "account_id",
                    "columns": {"account_id": "integer", "balance": "number", "region": "string"},
                },
            },
            "joins": [],
            "metrics": {"average_balance": {"aggregation": "avg", "table": "accounts", "column": "balance"}},
            "dimensions": {"region": {"table": "accounts", "column": "region", "type": "string"}},
            "filters": {"region": {"table": "accounts", "column": "region", "type": "string", "operators": ["eq"], "allowed_values": ["East"]}},
            "default_settings": {"root_table": "accounts", "default_limit": 100, "max_limit": 1000, "read_only": True},
        }
        result = validate_query_plan(
            "What is the average balance in each region for East?",
            self._empty_plan(filters=[{
                "field": "region", "operator": "eq", "value": "East",
            }]),
            catalog=catalog,
        )
        self.assertEqual(result["filters"], [{
            "field": "region", "operator": "eq", "value": "East",
        }])


    def test_multiple_date_columns_are_resolved_from_question_context(self):
        catalog = {
            "dataset_id": "multi_date_test",
            "tables": {
                "orders": {"columns": {"order_date": "date"}},
                "shipments": {"columns": {"ship_date": "date"}},
            },
            "metrics": {
                "total_orders": {
                    "aggregation": "count",
                    "table": "orders",
                    "column": "order_id",
                }
            },
            "dimensions": {
                "order_date_year": {
                    "table": "orders",
                    "column": "order_date",
                    "transform": "year",
                },
                "ship_date_year": {
                    "table": "shipments",
                    "column": "ship_date",
                    "transform": "year",
                },
            },
            "filters": {},
            "date_columns": {},
            "default_settings": {
                "default_date_column": None,
            },
        }

        test_cases = [
            ("Show orders by year.", "order_date_year"),
            ("Show shipments by year.", "ship_date_year"),
        ]

        for question, expected_dimension in test_cases:
            with self.subTest(question=question):
                plan = {
                    "query_type": "aggregation",
                    "metrics": ["total_orders"],
                    "filters": [],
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

                self.assertIn(
                    expected_dimension,
                    result["dimensions"],
                )

        ambiguous_result = validate_query_plan(
            "Show revenue by year.",
            {
                "query_type": "aggregation",
                "metrics": ["total_orders"],
                "filters": [],
                "dimensions": [],
                "periods": [],
                "order_by": [],
                "limit": None,
            },
            catalog=catalog,
        )

        self.assertNotIn("order_date_year", ambiguous_result["dimensions"])
        self.assertNotIn("ship_date_year", ambiguous_result["dimensions"])

    def test_date_filter_uses_the_date_column_resolved_from_question_context(self):
        catalog = {
            "dataset_id": "multi_date_test",
            "tables": {
                "orders": {"columns": {"order_date": "date"}},
                "shipments": {"columns": {"ship_date": "date"}},
            },
            "metrics": {
                "total_orders": {
                    "aggregation": "count",
                    "table": "orders",
                    "column": "order_id",
                }
            },
            "dimensions": {
                "order_date_year": {
                    "table": "orders",
                    "column": "order_date",
                    "transform": "year",
                },
                "ship_date_year": {
                    "table": "shipments",
                    "column": "ship_date",
                    "transform": "year",
                },
            },
            "filters": {},
            "date_columns": {},
            "default_settings": {
                "default_date_column": None,
            },
        }

        test_cases = [
            ("Show orders in 2024.", "order_date"),
            ("Show shipments in 2024.", "ship_date"),
        ]

        for question, expected_column in test_cases:
            with self.subTest(question=question):
                plan = {
                    "query_type": "aggregation",
                    "metrics": ["total_orders"],
                    "filters": [],
                    "dimensions": [],
                    "periods": [{
                        "label": "2024",
                        "start_date": "2024-01-01",
                        "end_date": "2025-01-01",
                    }],
                    "order_by": [],
                    "limit": None,
                }

                result = validate_query_plan(
                    question,
                    plan,
                    catalog=catalog,
                )

                self.assertEqual(
                    result["periods"][0].get("date_column"),
                    expected_column,
                )

    def test_qualified_table_column_grouping_is_detected(self):
        catalog = {
            "dataset_id": "custom_dataset",
            "tables": {
                "departments": {
                    "primary_key": "department_id",
                    "columns": {
                        "department_id": "integer",
                        "department_name": "string",
                    },
                },
            },
            "metrics": {},
            "dimensions": {
                "department_name": {
                    "table": "departments",
                    "column": "department_name",
                },
            },
            "filters": {},
            "joins": [],
            "date_columns": {},
        }

        plan = {
            "query_type": "aggregation",
            "metrics": ["count_departments"],
            "filters": [],
            "dimensions": [],
            "periods": [],
            "order_by": [],
            "limit": 100,
        }

        result = validate_query_plan(
            "Show count for each departments.department_name.",
            plan,
            catalog=catalog,
        )

        self.assertIn(
            "department_name",
            result["dimensions"],
        )

if __name__ == "__main__":
    unittest.main()
