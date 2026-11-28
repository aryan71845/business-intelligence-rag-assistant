
import io
import unittest

import pandas as pd

from ingestion.schema_profiler import (
    profile_csv,
    profile_dataframe,
)


class TestSchemaProfiler(unittest.TestCase):

    def setUp(self):
        self.data = pd.DataFrame({
            "employee_id": [101, 102, 103],
            "department": ["Engineering", "Sales", "HR"],
            "salary": [75000, 62000, 58000],
            "hire_date": [
                "2024-01-15",
                "2023-08-20",
                "2025-02-10",
            ],
        })

    def test_dataset_dimensions(self):
        result = profile_dataframe(self.data)

        self.assertEqual(result["row_count"], 3)
        self.assertEqual(result["column_count"], 4)

    def test_data_types_are_detected(self):
        result = profile_dataframe(self.data)

        types = {
            column["name"]: column["data_type"]
            for column in result["columns"]
        }

        self.assertEqual(types["employee_id"], "text")
        self.assertEqual(types["department"], "text")
        self.assertEqual(types["salary"], "integer")
        self.assertEqual(types["hire_date"], "datetime")

    def test_primary_key_candidate_is_detected(self):
        result = profile_dataframe(self.data)

        self.assertEqual(
            result["primary_key_candidates"],
            ["employee_id"],
        )

    def test_missing_values_are_counted(self):
        dataframe = self.data.copy()
        dataframe.loc[0, "salary"] = None

        result = profile_dataframe(dataframe)

        salary = next(
            column for column in result["columns"]
            if column["name"] == "salary"
        )

        self.assertEqual(salary["missing_count"], 1)
        self.assertEqual(salary["missing_percentage"], 33.33)

    def test_duplicate_rows_are_counted(self):
        dataframe = pd.concat(
            [self.data, self.data.iloc[[0]]],
            ignore_index=True,
        )

        result = profile_dataframe(dataframe)

        self.assertEqual(result["duplicate_row_count"], 1)

    def test_sample_values_respect_limit(self):
        result = profile_dataframe(self.data, sample_size=2)

        department = next(
            column for column in result["columns"]
            if column["name"] == "department"
        )

        self.assertEqual(
            department["sample_values"],
            ["Engineering", "Sales"],
        )

    def test_csv_profiling(self):
        csv_data = io.StringIO(
            "employee_id,salary\n101,75000\n102,62000\n"
        )

        result = profile_csv(csv_data)

        self.assertEqual(result["row_count"], 2)
        self.assertEqual(result["column_count"], 2)

    def test_invalid_sample_size(self):
        with self.assertRaises(ValueError):
            profile_dataframe(self.data, sample_size=0)

    def test_empty_dataframe_is_rejected(self):
        with self.assertRaises(ValueError):
            profile_dataframe(pd.DataFrame())
    def test_semantic_roles_are_detected(self):
        result = profile_dataframe(self.data)

        profiles = {
            column["name"]: column["semantic_profile"]
            for column in result["columns"]
        }

        self.assertEqual(profiles["employee_id"]["role"], "id")
        self.assertEqual(profiles["department"]["role"], "dimension")
        self.assertEqual(profiles["salary"]["role"], "measure")
        self.assertEqual(profiles["hire_date"]["role"], "date")

    def test_numeric_default_aggregation_is_suggested(self):
        result = profile_dataframe(self.data)

        salary = next(
            column["semantic_profile"]
            for column in result["columns"]
            if column["name"] == "salary"
        )

        self.assertEqual(salary["default_aggregation"], "avg")
        self.assertEqual(salary["approval_status"], "pending")

    def test_percentage_scale_is_suggested(self):
        dataframe = pd.DataFrame({
            "conversion_rate": [0.1, 0.5, 0.9]
        })

        result = profile_dataframe(dataframe)
        profile = result["columns"][0]["semantic_profile"]

        self.assertEqual(profile["percentage_scale"], "0_to_1")
        self.assertEqual(profile["approval_status"], "pending")

    def test_unknown_unit_and_direction_are_not_invented(self):
        result = profile_dataframe(self.data)

        salary = next(
            column["semantic_profile"]
            for column in result["columns"]
            if column["name"] == "salary"
        )

        self.assertIsNone(salary["unit"])
        self.assertIsNone(salary["better_direction"])
    def test_semantic_fields_have_independent_pending_approvals(self):
        dataframe = pd.DataFrame({
            "revenue": [100, 200, 300]
        })

        result = profile_dataframe(dataframe)

        revenue_column = next(
            column
            for column in result["columns"]
            if column["name"] == "revenue"
        )

        approvals = revenue_column["semantic_profile"]["field_approval"]

        self.assertEqual(
            approvals,
            {
                "role": "pending",
                "default_aggregation": "pending",
                "unit": "pending",
                "percentage_scale": "pending",
                "better_direction": "pending",
            },
        )
if __name__ == "__main__":
    unittest.main()
