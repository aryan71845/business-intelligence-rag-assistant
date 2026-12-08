
import unittest
import pandas as pd

from ingestion.catalog_generator import generate_dataset_catalog
from ingestion.catalog_adapter import build_query_catalog
from sql.plan_compiler import build_from_clause

class TestCatalogAdapter(unittest.TestCase):

    def setUp(self):
        self.branches = pd.DataFrame({
            "branch_code": ["B01", "B02", "B03"],
            "municipality": ["Delhi", "Jaipur", "Pune"]
        })

    def _generate_catalog(self, dataframe):
        return generate_dataset_catalog({
            "branches": dataframe
        })

    def test_builds_catalog_with_detected_primary_key(self):
        generated = self._generate_catalog(self.branches)

        catalog = build_query_catalog(
            generated,
            dataset_name="Branch Analytics"
        )

        self.assertEqual(
            catalog["tables"]["branches"]["primary_key"],
            "branch_code"
        )

    def test_accepts_valid_confirmed_primary_key(self):
        generated = self._generate_catalog(self.branches)

        catalog = build_query_catalog(
            generated,
            confirmed_primary_keys={
                "branches": "branch_code"
            }
        )

        self.assertEqual(
            catalog["tables"]["branches"]["primary_key"],
            "branch_code"
        )

    def test_rejects_non_unique_confirmed_primary_key(self):
        branches = pd.DataFrame({
            "branch_code": ["B01", "B01", "B03"],
            "municipality": ["Delhi", "Jaipur", "Pune"]
        })

        generated = self._generate_catalog(branches)

        with self.assertRaises(ValueError):
            build_query_catalog(
                generated,
                confirmed_primary_keys={
                    "branches": "branch_code"
                }
            )

    def test_rejects_confirmed_primary_key_with_missing_values(self):
        branches = pd.DataFrame({
            "branch_code": ["B01", None, "B03"],
            "municipality": ["Delhi", "Jaipur", "Pune"]
        })

        generated = self._generate_catalog(branches)

        with self.assertRaises(ValueError):
            build_query_catalog(
                generated,
                confirmed_primary_keys={
                    "branches": "branch_code"
                }
            )
    def test_one_to_one_relationship_creates_only_one_join(self):
        departments = pd.DataFrame({
            "department_code": ["D01", "D02", "D03"],
            "department_name": ["HR", "IT", "Finance"]
        })

        managers = pd.DataFrame({
            "department_code": ["D01", "D02", "D03"],
            "manager_name": ["Alice", "Bob", "Charlie"]
        })

        generated = generate_dataset_catalog({
            "departments": departments,
            "managers": managers
        })

        catalog = build_query_catalog(generated)

        self.assertEqual(len(catalog["joins"]), 1)

        join = catalog["joins"][0]

        self.assertEqual(
            {join["left_table"], join["right_table"]},
            {"departments", "managers"}
        )

        self.assertEqual(join["left_column"], "department_code")
        self.assertEqual(join["right_column"], "department_code")
    def test_generates_four_metrics_for_numeric_columns(self):
        dataframe = pd.DataFrame({
            "employee_code": ["E01", "E02", "E03"],
            "salary": [50000, 60000, 70000],
            "absent_days": [2, 4, 1],
            "department": ["HR", "IT", "Finance"],
        })

        generated = self._generate_catalog(dataframe)
        catalog = build_query_catalog(generated)

        metrics = catalog["metrics"]

        for column in ("salary", "absent_days"):
            for aggregation in ("sum", "avg", "min", "max"):
                metric_name = f"branches_{column}_{aggregation}"

                self.assertIn(metric_name, metrics)
                self.assertEqual(
                    metrics[metric_name]["aggregation"],
                    aggregation,
                )
                self.assertEqual(
                    metrics[metric_name]["column"],
                    column,
                )

    def test_does_not_generate_numeric_metrics_for_text_columns(self):
        generated = self._generate_catalog(self.branches)
        catalog = build_query_catalog(generated)

        metrics = catalog["metrics"]

        self.assertNotIn("branches_municipality_sum", metrics)
        self.assertNotIn("branches_municipality_avg", metrics)

    def test_semantic_profiles_are_preserved_in_query_catalog(self):
        dataframe = pd.DataFrame({
            "employee_code": ["E01", "E02", "E03"],
            "salary": [50000, 60000, 70000],
            "department": ["HR", "IT", "Finance"],
        })

        generated = self._generate_catalog(dataframe)
        catalog = build_query_catalog(generated)

        salary_profile = (
            catalog["tables"]["branches"]
            ["semantic_profiles"]["salary"]
        )

        self.assertEqual(
            salary_profile["role"],
            "measure"
        )
        self.assertEqual(
            salary_profile["default_aggregation"],
            "avg"
        )

    def test_semantic_profiles_remain_pending_approval(self):
        dataframe = pd.DataFrame({
            "employee_code": ["E01", "E02", "E03"],
            "salary": [50000, 60000, 70000],
        })

        generated = self._generate_catalog(dataframe)
        catalog = build_query_catalog(generated)

        salary_profile = (
            catalog["tables"]["branches"]
            ["semantic_profiles"]["salary"]
        )

        self.assertEqual(
            salary_profile["approval_status"],
            "pending"
        )
    def test_parent_with_multiple_children_is_selected_as_root(self):
        departments = pd.DataFrame({
            "department_id": ["D1", "D2"],
            "department_name": ["HR", "IT"],
        })

        employees = pd.DataFrame({
            "employee_id": ["E1", "E2", "E3"],
            "department_id": ["D1", "D1", "D2"],
        })

        payroll = pd.DataFrame({
            "payroll_id": ["P1", "P2", "P3"],
            "department_id": ["D1", "D2", "D2"],
        })

        generated = generate_dataset_catalog({
            "departments": departments,
            "employees": employees,
            "payroll": payroll,
        })

        catalog = build_query_catalog(generated)

        self.assertEqual(
            catalog["default_settings"]["root_table"],
            "departments",
        )

        from_clause = build_from_clause(
            {"employees", "payroll"},
            catalog,
        )

        self.assertIn("FROM departments", from_clause)
        self.assertIn("LEFT JOIN employees", from_clause)
        self.assertIn("LEFT JOIN payroll", from_clause)
if __name__ == "__main__":
    unittest.main()
