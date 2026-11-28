
import unittest
from io import BytesIO, StringIO

import pandas as pd

from ingestion.file_loader import load_uploaded_files


class TestFileLoader(unittest.TestCase):

    def setUp(self):
        self.csv_content = StringIO(
            "customer_id,name\n1,A\n2,B\n"
        )
        self.csv_content.name = "customers.csv"

    def test_loads_csv_file(self):
        result = load_uploaded_files([self.csv_content])

        self.assertIn("customers", result)
        self.assertEqual(len(result["customers"]), 2)

    def test_loads_excel_file(self):
        buffer = BytesIO()

        dataframe = pd.DataFrame({
            "product_id": [1, 2],
            "name": ["A", "B"]
        })

        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            dataframe.to_excel(writer, index=False)

        buffer.seek(0)
        buffer.name = "products.xlsx"

        result = load_uploaded_files([buffer])

        self.assertIn("products", result)
        self.assertEqual(len(result["products"]), 2)

    def test_loads_multiple_files(self):
        csv_file = StringIO("id\n1\n2\n")
        csv_file.name = "customers.csv"

        result = load_uploaded_files([
            csv_file,
            self._make_excel_file()
        ])

        self.assertEqual(len(result), 2)

    def test_normalises_table_names(self):
        csv_file = StringIO("id\n1\n")
        csv_file.name = "Customer Data.csv"

        result = load_uploaded_files([csv_file])

        self.assertIn("customer_data", result)

    def test_rejects_unsupported_format(self):
        file = StringIO("data\n1\n")
        file.name = "data.json"

        with self.assertRaises(ValueError):
            load_uploaded_files([file])

    def test_rejects_duplicate_table_names(self):
        first = StringIO("id\n1\n")
        first.name = "customer-data.csv"

        second = StringIO("id\n2\n")
        second.name = "customer_data.csv"

        with self.assertRaises(ValueError):
            load_uploaded_files([first, second])

    def test_rejects_empty_file_list(self):
        with self.assertRaises(ValueError):
            load_uploaded_files([])

    def test_rejects_empty_dataset(self):
        file = StringIO("id,name\n")
        file.name = "empty.csv"

        with self.assertRaises(ValueError):
            load_uploaded_files([file])

    @staticmethod
    def _make_excel_file():
        buffer = BytesIO()

        dataframe = pd.DataFrame({
            "order_id": [101, 102]
        })

        with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
            dataframe.to_excel(writer, index=False)

        buffer.seek(0)
        buffer.name = "orders.xlsx"

        return buffer


if __name__ == "__main__":
    unittest.main()
