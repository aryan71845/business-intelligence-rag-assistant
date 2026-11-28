
import unittest

from sql.llm_text_to_sql import validate_question_filters


class TestGroupingValidation(unittest.TestCase):

    def test_city_and_year_grouping_accepted(self):
        question = "Show completed revenue by city and year"
        sql = """
            SELECT c.city, SUBSTR(o.order_date, 1, 4) AS year,
                   SUM(o.revenue) AS completed_revenue
            FROM orders o
            JOIN customers c ON o.customer_id = c.customer_id
            GROUP BY c.city, SUBSTR(o.order_date, 1, 4)
        """
        validate_question_filters(question, sql)

    def test_city_only_grouping_rejected(self):
        question = "Show completed revenue by city and year"
        sql = """
            SELECT c.city, SUM(o.revenue) AS completed_revenue
            FROM orders o
            JOIN customers c ON o.customer_id = c.customer_id
            GROUP BY c.city
        """
        with self.assertRaises(ValueError):
            validate_question_filters(question, sql)

    def test_year_only_grouping_accepted(self):
        question = "Show completed revenue by year"
        sql = """
            SELECT SUBSTR(o.order_date, 1, 4) AS year,
                   SUM(o.revenue) AS completed_revenue
            FROM orders o
            GROUP BY SUBSTR(o.order_date, 1, 4)
        """
        validate_question_filters(question, sql)

    def test_year_grouping_missing_rejected(self):
        question = "Show completed revenue by year"
        sql = """
            SELECT SUM(o.revenue) AS completed_revenue
            FROM orders o
        """
        with self.assertRaises(ValueError):
            validate_question_filters(question, sql)


if __name__ == "__main__":
    unittest.main()
