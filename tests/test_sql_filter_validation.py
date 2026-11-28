from sql.llm_text_to_sql import validate_question_filters
from sql.text_to_sql import dimension_values, sql_literal

category = dimension_values("category")[0]
question = f"Show revenue for {category}"

test_cases = {
    "Short alias": f"""
        SELECT SUM(o.revenue)
        FROM orders o
        JOIN products p ON o.product_id = p.product_id
        WHERE LOWER(TRIM(p.category)) = {sql_literal(category)}
    """,
    "AS alias": f"""
        SELECT SUM(o.revenue)
        FROM orders o
        JOIN products AS prod ON o.product_id = prod.product_id
        WHERE LOWER(TRIM(prod.category)) = {sql_literal(category)}
    """,
    "No alias": f"""
        SELECT SUM(orders.revenue)
        FROM orders
        JOIN products ON orders.product_id = products.product_id
        WHERE LOWER(TRIM(products.category)) = {sql_literal(category)}
    """,
}

for name, sql in test_cases.items():
    try:
        validate_question_filters(
            question,
            sql,
            enforce_source_tables=True,
        )
        print(f"PASS: {name}")
    except ValueError as error:
        print(f"FAIL: {name} - {error}")

segment = dimension_values("segment")[0]
segment_question = f"Show revenue for {segment} customers"

segment_test_cases = {
    "Segment short alias": f"""
        SELECT SUM(o.revenue)
        FROM orders o
        JOIN customers c ON o.customer_id = c.customer_id
        WHERE LOWER(TRIM(c.segment)) = {sql_literal(segment)}
    """,
    "Segment AS alias": f"""
        SELECT SUM(o.revenue)
        FROM orders o
        JOIN customers AS cust ON o.customer_id = cust.customer_id
        WHERE LOWER(TRIM(cust.segment)) = {sql_literal(segment)}
    """,
    "Segment no alias": f"""
        SELECT SUM(orders.revenue)
        FROM orders
        JOIN customers ON orders.customer_id = customers.customer_id
        WHERE LOWER(TRIM(customers.segment)) = {sql_literal(segment)}
    """,
}

for name, sql in segment_test_cases.items():
    try:
        validate_question_filters(
            segment_question,
            sql,
            enforce_source_tables=True,
        )
        print(f"PASS: {name}")
    except ValueError as error:
        print(f"FAIL: {name} - {error}")