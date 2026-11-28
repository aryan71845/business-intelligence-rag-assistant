
import unittest
import pandas as pd

from ingestion.relationship_detector import detect_relationships


class TestRelationshipDetector(unittest.TestCase):

    def setUp(self):
        self.customers = pd.DataFrame({
            "customer_id": [1, 2, 3],
            "customer_name": ["A", "B", "C"]
        })

        self.orders = pd.DataFrame({
            "order_id": [101, 102, 103, 104],
            "customer_id": [1, 2, 2, 3]
        })
    def test_detects_customer_relationship(self):
        result = detect_relationships({
            "customers": self.customers,
            "orders": self.orders
        })

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["child_table"], "orders")
        self.assertEqual(result[0]["parent_table"], "customers")
        self.assertEqual(result[0]["relationship"], "many-to-one")
        self.assertEqual(result[0]["match_rate"], 1.0)
    def test_detects_relationship_with_generic_column_names(self):
        branches = pd.DataFrame({
            "branch_code": ["B01", "B02", "B03"],
            "municipality": ["Delhi", "Jaipur", "Pune"]
        })

        loans = pd.DataFrame({
            "loan_ref": ["L001", "L002", "L003", "L004"],
            "branch_code": ["B01", "B01", "B02", "B03"]
        })

        result = detect_relationships({
            "branches": branches,
            "loans": loans
        })

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["child_table"], "loans")
        self.assertEqual(result[0]["child_column"], "branch_code")
        self.assertEqual(result[0]["parent_table"], "branches")
        self.assertEqual(result[0]["parent_column"], "branch_code")
        self.assertEqual(result[0]["relationship"], "many-to-one")
        self.assertEqual(result[0]["match_rate"], 1.0)

    def test_rejects_non_unique_parent_key(self):
        duplicate_customers = pd.DataFrame({
            "customer_id": [1, 1, 2]
        })

        result = detect_relationships({
            "customers": duplicate_customers,
            "orders": self.orders
        })

        self.assertEqual(result, [])

    def test_rejects_low_match_rate(self):
        orders = pd.DataFrame({
            "customer_id": [1, 2, 99, 100]
        })

        result = detect_relationships({
            "customers": self.customers,
            "orders": orders
        })

        self.assertEqual(result, [])
    def test_rejects_unrelated_columns_with_matching_names(self):
        sales = pd.DataFrame({
            "year": [2024, 2025, 2026],
            "revenue": [1000, 2000, 3000]
        })

        weather = pd.DataFrame({
            "year": [2024, 2025, 2026],
            "temperature": [25, 30, 28]
        })

        result = detect_relationships({
            "sales": sales,
            "weather": weather
        })

        self.assertEqual(result, [])
    def test_detects_one_to_one_relationship(self):
        departments = pd.DataFrame({
            "department_code": ["D01", "D02", "D03"]
        })

        managers = pd.DataFrame({
            "department_code": ["D01", "D02", "D03"]
        })

        result = detect_relationships({
            "departments": departments,
            "managers": managers
        })

        self.assertEqual(len(result), 2)
        self.assertTrue(
            all(
                relationship["relationship"] == "one-to-one"
                for relationship in result
            )
        )
    def test_requires_two_dataframes(self):
        with self.assertRaises(ValueError):
            detect_relationships({
                "customers": self.customers
            })

    def test_rejects_invalid_match_rate(self):
        with self.assertRaises(ValueError):
            detect_relationships({
                "customers": self.customers,
                "orders": self.orders
            }, min_match_rate=0)


if __name__ == "__main__":
    unittest.main()
