import unittest

from ingestion.semantic_clarification import (
    apply_semantic_clarification,
)


class TestSemanticClarificationUpdate(unittest.TestCase):

    def setUp(self):
        self.catalog = {
            "tables": {
                "loans": {
                    "semantic_profiles": {
                        "loan_ref": {
                            "role": "dimension",
                            "field_approval": {
                                "role": "pending",
                                "default_aggregation": "pending",
                                "unit": "pending",
                            },
                        }
                    }
                }
            }
        }

    def test_saves_confirmed_role(self):
        apply_semantic_clarification(
            self.catalog, "loans", "loan_ref", "id"
        )

        profile = self.catalog["tables"]["loans"][
            "semantic_profiles"
        ]["loan_ref"]

        self.assertEqual(profile["role"], "id")
        self.assertEqual(
            profile["field_approval"]["role"], "approved"
        )

    def test_does_not_approve_other_fields(self):
        apply_semantic_clarification(
            self.catalog, "loans", "loan_ref", "id"
        )

        approvals = self.catalog["tables"]["loans"][
            "semantic_profiles"
        ]["loan_ref"]["field_approval"]

        self.assertEqual(
            approvals["default_aggregation"], "pending"
        )
        self.assertEqual(approvals["unit"], "pending")

    def test_rejects_invalid_role(self):
        with self.assertRaises(ValueError):
            apply_semantic_clarification(
                self.catalog, "loans", "loan_ref", "unknown"
            )

    def test_rejects_unknown_column(self):
        with self.assertRaises(ValueError):
            apply_semantic_clarification(
                self.catalog, "loans", "unknown_column", "id"
            )

    def test_rejects_unknown_table(self):
        with self.assertRaises(ValueError):
            apply_semantic_clarification(
                self.catalog, "unknown_table", "loan_ref", "id"
            )


if __name__ == "__main__":
    unittest.main()