
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import query_pipeline

from ingestion.file_loader import load_uploaded_files
from ingestion.catalog_generator import generate_dataset_catalog
from ingestion.catalog_adapter import build_query_catalog
from ingestion.database_writer import write_dataset_database


class TestCustomDatasetPipeline(unittest.TestCase):

    def test_analyze_question_uses_uploaded_dataset_database(self):

        branches = io.BytesIO(
            b"branch_code,municipality,branch_type\n"
            b"B01,Delhi,Central\n"
            b"B02,Delhi,Community\n"
            b"B03,Jaipur,Central\n"
            b"B04,Pune,Community\n"
        )
        branches.name = "branches.csv"

        loans = io.BytesIO(
            b"loan_ref,branch_code,loan_date,item_category\n"
            b"L001,B01,2026-01-02,Book\n"
            b"L002,B01,2026-01-03,Magazine\n"
            b"L003,B02,2026-01-04,Book\n"
            b"L004,B02,2026-01-05,Journal\n"
            b"L005,B03,2026-01-06,Book\n"
            b"L006,B03,2026-01-07,Magazine\n"
            b"L007,B04,2026-01-08,Journal\n"
        )
        loans.name = "loans.csv"

        dataframes = load_uploaded_files([branches, loans])
        generated_catalog = generate_dataset_catalog(dataframes)

        plan = {
            "metrics": ["loans_count"],
            "dimensions": ["municipality"],
            "filters": [],
            "periods": [],
            "order_by": [],
            "limit": 100,
        }

        with tempfile.TemporaryDirectory() as temp_dir:

            database_path = write_dataset_database(
                dataframes,
                Path(temp_dir) / "uploaded_dataset.db",
            )

            catalog = build_query_catalog(
                generated_catalog,
                dataset_name="Branches and Loans",
                database_file=database_path,
            )

            with patch.object(
                query_pipeline,
                "generate",
                return_value=json.dumps(plan),
            ):
                result = query_pipeline.analyze_question(
                    "Show loans count by municipality",
                    provider="ollama",
                    catalog=catalog,
                )

            self.assertEqual(result.route, "SQL")
            self.assertEqual(result.sql_method, "structured_plan")

            self.assertEqual(
                result.columns,
                ["municipality", "loans_count"],
            )

            self.assertEqual(
                result.rows,
                [
                    ["Delhi", 4],
                    ["Jaipur", 2],
                    ["Pune", 1],
                ],
            )

            self.assertIn("FROM branches", result.sql)
            self.assertIn("LEFT JOIN loans", result.sql)


if __name__ == "__main__":
    unittest.main()
