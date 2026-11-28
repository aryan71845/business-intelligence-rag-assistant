
import unittest
import pandas as pd

from ingestion.catalog_generator import generate_dataset_catalog


class TestCatalogGenerator(unittest.TestCase):

    def setUp(self):
        self.customers = pd.DataFrame({
            "customer_id": [1, 2, 3],
            "customer_name": ["A", "B", "C"],
            "city": ["Delhi", "Mumbai", "Pune"]
        })

        self.orders = pd.DataFrame({
            "order_id": [101, 102, 103, 104],
            "customer_id": [1, 2, 2, 3],
            "amount": [500, 700, 300, 900]
        })

    def test_catalog_contains_all_tables(self):
        catalog = generate_dataset_catalog({
            "customers": self.customers,
            "orders": self.orders
        })

        self.assertEqual(catalog["table_count"], 2)
        self.assertIn("customers", catalog["tables"])
        self.assertIn("orders", catalog["tables"])

    def test_table_dimensions_are_generated(self):
        catalog = generate_dataset_catalog({
            "customers": self.customers
        })

        customers = catalog["tables"]["customers"]

        self.assertEqual(customers["row_count"], 3)
        self.assertEqual(customers["column_count"], 3)

    def test_column_metadata_is_generated(self):
        catalog = generate_dataset_catalog({
            "customers": self.customers
        })

        columns = catalog["tables"]["customers"]["columns"]

        self.assertIn("customer_id", columns)
        self.assertEqual(
            columns["customer_id"]["data_type"],
            "text"
        )
        self.assertIn("description", columns["city"])

    def test_primary_key_candidates_are_preserved(self):
        catalog = generate_dataset_catalog({
            "customers": self.customers
        })

        candidates = catalog["tables"]["customers"][
            "primary_key_candidates"
        ]

        self.assertIn("customer_id", candidates)

    def test_relationships_are_included(self):
        catalog = generate_dataset_catalog({
            "customers": self.customers,
            "orders": self.orders
        })

        self.assertEqual(len(catalog["relationships"]), 1)
        self.assertEqual(
            catalog["relationships"][0]["child_table"],
            "orders"
        )
    def test_generates_catalog_for_generic_dataset(self):
        branches = pd.DataFrame({
            "branch_code": ["B01", "B02", "B03"],
            "municipality": ["Delhi", "Jaipur", "Pune"],
            "branch_type": ["Central", "Community", "Central"]
        })

        loans = pd.DataFrame({
            "loan_ref": ["L001", "L002", "L003", "L004"],
            "branch_code": ["B01", "B01", "B02", "B03"],
            "item_category": ["Book", "Magazine", "Book", "Journal"]
        })

        catalog = generate_dataset_catalog({
            "branches": branches,
            "loans": loans
        })

        self.assertEqual(catalog["table_count"], 2)
        self.assertIn("branches", catalog["tables"])
        self.assertIn("loans", catalog["tables"])

        self.assertIn(
            "branch_code",
            catalog["tables"]["branches"]["primary_key_candidates"]
        )

        self.assertEqual(len(catalog["relationships"]), 1)
        self.assertEqual(
            catalog["relationships"][0]["child_table"],
            "loans"
        )
        self.assertEqual(
            catalog["relationships"][0]["parent_table"],
            "branches"
        )

    def test_empty_input_is_rejected(self):
        with self.assertRaises(ValueError):
            generate_dataset_catalog({})

    def test_invalid_sample_size_is_rejected(self):
        with self.assertRaises(ValueError):
            generate_dataset_catalog(
                {"customers": self.customers},
                sample_size=0
            )


if __name__ == "__main__":
    unittest.main()
