
import unittest

from sql.llm_text_to_sql import validate_question_filters


class TestQuarterFilterValidation(unittest.TestCase):

    def validate_comparison(self, question, periods):
        queries = []

        for city, year, quarter in periods:
            month = (quarter - 1) * 3 + 1
            end_month = month + 3

            start = f"{year}-{month:02d}-01"
            end = (
                f"{year + (end_month > 12)}-"
                f"{(end_month - 1) % 12 + 1:02d}-01"
            )

            queries.append(f"""
                SELECT SUM(o.revenue) AS completed_revenue
                FROM orders o
                JOIN customers c ON o.customer_id = c.customer_id
                WHERE LOWER(c.city) = '{city.lower()}'
                  AND o.status = 'Completed'
                  AND o.order_date >= '{start}'
                  AND o.order_date < '{end}'
            """)

        sql = " UNION ALL ".join(queries)
        validate_question_filters(question, sql)

    def test_city_quarters_normal_order(self):
        self.validate_comparison(
            "Compare completed revenue for Delhi Q1 2024 and Mumbai Q2 2025",
            [("Delhi", 2024, 1), ("Mumbai", 2025, 2)],
        )

    def test_city_quarters_reversed_order(self):
        self.validate_comparison(
            "Compare completed revenue for Mumbai Q2 2025 and Delhi Q1 2024",
            [("Mumbai", 2025, 2), ("Delhi", 2024, 1)],
        )

    def test_different_cities_same_quarter(self):
        self.validate_comparison(
            "Compare completed revenue for Delhi and Mumbai Q1 2024",
            [("Delhi", 2024, 1), ("Mumbai", 2024, 1)],
        )


if __name__ == "__main__":
    unittest.main()

