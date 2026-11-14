import pandas as pd
from sqlalchemy import create_engine

# Load CSV files
customers = pd.read_csv("data/customers.csv")
products = pd.read_csv("data/products.csv")
orders = pd.read_csv("data/orders.csv")

# Create SQLite database
engine = create_engine("sqlite:///business.db")

# Store data as tables
customers.to_sql("customers", engine, if_exists="replace", index=False)
products.to_sql("products", engine, if_exists="replace", index=False)
orders.to_sql("orders", engine, if_exists="replace", index=False)

print("Database created successfully!")
print("Tables: customers, products, orders")