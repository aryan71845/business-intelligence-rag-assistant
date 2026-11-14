import sqlite3

# Connect to database
connection = sqlite3.connect("business.db")
cursor = connection.cursor()

# Calculate total completed revenue
cursor.execute("""
    SELECT SUM(revenue)
    FROM orders
    WHERE status = 'Completed'
""")

result = cursor.fetchone()

print("Total completed revenue:", result[0])

connection.close()