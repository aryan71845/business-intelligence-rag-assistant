
import unittest

from ingestion.calculated_metrics import (
    validate_calculated_expression,
)


class TestCalculatedMetrics(unittest.TestCase):

    def setUp(self):
        self.allowed_columns = {
            "revenue",
            "cost",
            "units",
            "profit",
        }

    def test_accepts_basic_subtraction(self):
        result = validate_calculated_expression(
            "revenue - cost",
            self.allowed_columns,
        )

        self.assertEqual(
            result["columns"],
            ["revenue", "cost"],
        )

    def test_accepts_division_and_multiplication(self):
        result = validate_calculated_expression(
            "(revenue / units) * 100",
            self.allowed_columns,
        )

        self.assertEqual(
            result["columns"],
            ["revenue", "units"],
        )

    def test_accepts_nested_parentheses(self):
        result = validate_calculated_expression(
            "(revenue - cost) / revenue",
            self.allowed_columns,
        )

        self.assertEqual(
            result["columns"],
            ["revenue", "cost"],
        )

    def test_accepts_unary_negative(self):
        result = validate_calculated_expression(
            "-cost + revenue",
            self.allowed_columns,
        )

        self.assertEqual(
            result["columns"],
            ["cost", "revenue"],
        )

    def test_accepts_numeric_constants(self):
        result = validate_calculated_expression(
            "revenue * 1.18",
            self.allowed_columns,
        )

        self.assertEqual(result["columns"], ["revenue"])

    def test_rejects_unknown_column(self):
        with self.assertRaisesRegex(ValueError, "not an approved"):
            validate_calculated_expression(
                "revenue - unknown_column",
                self.allowed_columns,
            )

    def test_rejects_function_calls(self):
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            validate_calculated_expression(
                "sum(revenue)",
                self.allowed_columns,
            )

    def test_rejects_python_execution(self):
        with self.assertRaises(ValueError):
            validate_calculated_expression(
                "__import__('os').system('dir')",
                self.allowed_columns,
            )

    def test_rejects_exponentiation(self):
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            validate_calculated_expression(
                "revenue ** 2",
                self.allowed_columns,
            )

    def test_rejects_modulo(self):
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            validate_calculated_expression(
                "revenue % 2",
                self.allowed_columns,
            )

    def test_rejects_constant_division_by_zero(self):
        with self.assertRaisesRegex(ValueError, "zero"):
            validate_calculated_expression(
                "revenue / 0",
                self.allowed_columns,
            )

    def test_rejects_string_constants(self):
        with self.assertRaisesRegex(ValueError, "numeric"):
            validate_calculated_expression(
                "revenue + '100'",
                self.allowed_columns,
            )

    def test_rejects_boolean_constants(self):
        with self.assertRaisesRegex(ValueError, "numeric"):
            validate_calculated_expression(
                "revenue + True",
                self.allowed_columns,
            )

    def test_rejects_empty_expression(self):
        with self.assertRaises(ValueError):
            validate_calculated_expression(
                "",
                self.allowed_columns,
            )

    def test_rejects_expression_without_columns(self):
        with self.assertRaisesRegex(ValueError, "at least one column"):
            validate_calculated_expression(
                "100 + 200",
                self.allowed_columns,
            )


    def make_catalog(self):
        return {
            "tables": {
                "transactions": {
                    "alias": "t1",
                    "columns": {
                        "revenue": "number",
                        "cost": "number",
                        "units": "integer",
                        "region": "string",
                        "transaction_id": "string",
                    },
                    "semantic_profiles": {
                        "revenue": {
                            "role": "measure",
                            "field_approval": {"role": "approved"},
                        },
                        "cost": {
                            "role": "measure",
                            "field_approval": {"role": "approved"},
                        },
                        "units": {
                            "role": "measure",
                            "field_approval": {"role": "approved"},
                        },
                        "region": {
                            "role": "dimension",
                            "field_approval": {"role": "approved"},
                        },
                        "transaction_id": {
                            "role": "id",
                            "field_approval": {"role": "approved"},
                        },
                    },
                }
            }
        }

    def test_compiles_subtraction_to_sql(self):
        from ingestion.calculated_metrics import (
            compile_calculated_expression,
        )

        result = compile_calculated_expression(
            "revenue - cost",
            "transactions",
            self.make_catalog(),
        )

        self.assertEqual(
            result["sql"],
            '(t1."revenue" - t1."cost")',
        )

    def test_compiles_division_with_nullif(self):
        from ingestion.calculated_metrics import (
            compile_calculated_expression,
        )

        result = compile_calculated_expression(
            "revenue / units",
            "transactions",
            self.make_catalog(),
        )

        self.assertEqual(
            result["sql"],
            '(t1."revenue" / NULLIF((t1."units"), 0))',
        )

    def test_compiles_nested_expression(self):
        from ingestion.calculated_metrics import (
            compile_calculated_expression,
        )

        result = compile_calculated_expression(
            "(revenue - cost) / revenue * 100",
            "transactions",
            self.make_catalog(),
        )

        self.assertIn("NULLIF", result["sql"])
        self.assertIn('t1."revenue"', result["sql"])
        self.assertIn('t1."cost"', result["sql"])

    def test_rejects_unapproved_measure(self):
        from ingestion.calculated_metrics import (
            compile_calculated_expression,
        )

        catalog = self.make_catalog()
        catalog["tables"]["transactions"][
            "semantic_profiles"
        ]["revenue"]["field_approval"]["role"] = "pending"

        with self.assertRaisesRegex(ValueError, "not an approved"):
            compile_calculated_expression(
                "revenue - cost",
                "transactions",
                catalog,
            )

    def test_rejects_approved_dimension(self):
        from ingestion.calculated_metrics import (
            compile_calculated_expression,
        )

        with self.assertRaisesRegex(ValueError, "not an approved"):
            compile_calculated_expression(
                "revenue + region",
                "transactions",
                self.make_catalog(),
            )

    def test_rejects_unknown_table(self):
        from ingestion.calculated_metrics import (
            compile_calculated_expression,
        )

        with self.assertRaisesRegex(ValueError, "Unknown table"):
            compile_calculated_expression(
                "revenue - cost",
                "unknown_table",
                self.make_catalog(),
            )

if __name__ == "__main__":
    unittest.main()
