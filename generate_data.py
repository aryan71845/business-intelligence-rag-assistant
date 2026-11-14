import pandas as pd
import numpy as np

np.random.seed(42)

# ---------------- CUSTOMERS ----------------
n_customers = 2000

cities = ["Delhi", "Mumbai", "Bengaluru", "Chennai", "Hyderabad", "Pune"]
segments = ["Consumer", "Corporate", "Small Business"]

customers = pd.DataFrame({
    "customer_id": range(1, n_customers + 1),
    "customer_name": [f"Customer_{i}" for i in range(1, n_customers + 1)],
    "city": np.random.choice(cities, n_customers),
    "segment": np.random.choice(segments, n_customers)
})

# ---------------- PRODUCTS ----------------
n_products = 100

categories = ["Electronics", "Clothing", "Home", "Beauty", "Sports"]

products = pd.DataFrame({
    "product_id": range(1, n_products + 1),
    "product_name": [f"Product_{i}" for i in range(1, n_products + 1)],
    "category": np.random.choice(categories, n_products),
    "price": np.random.randint(200, 50000, n_products)
})

# ---------------- ORDERS ----------------
n_orders = 20000

orders = pd.DataFrame({
    "order_id": range(1, n_orders + 1),
    "customer_id": np.random.randint(1, n_customers + 1, n_orders),
    "product_id": np.random.randint(1, n_products + 1, n_orders),
    "order_date": pd.to_datetime(
        np.random.choice(
            pd.date_range("2024-01-01", "2025-12-31"),
            n_orders
        )
    ),
    "quantity": np.random.randint(1, 6, n_orders),
    "status": np.random.choice(
        ["Completed", "Cancelled", "Refunded"],
        n_orders,
        p=[0.85, 0.10, 0.05]
    )
})

# Add product price
orders = orders.merge(
    products[["product_id", "price"]],
    on="product_id",
    how="left"
)

# Calculate revenue
orders["revenue"] = orders["price"] * orders["quantity"]

# Remove temporary price column
orders.drop(columns=["price"], inplace=True)

# ---------------- SAVE DATA ----------------
customers.to_csv("data/customers.csv", index=False)
products.to_csv("data/products.csv", index=False)
orders.to_csv("data/orders.csv", index=False)

print("Datasets generated successfully!")
print("Customers:", len(customers))
print("Products:", len(products))
print("Orders:", len(orders))