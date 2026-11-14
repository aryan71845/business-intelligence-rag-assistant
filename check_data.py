import pandas as pd

customers = pd.read_csv("data/customers.csv")
products = pd.read_csv("data/products.csv")
orders = pd.read_csv("data/orders.csv")

print("\nCUSTOMERS")
print(customers.head())
print(customers.shape)

print("\nPRODUCTS")
print(products.head())
print(products.shape)

print("\nORDERS")
print(orders.head())
print(orders.shape)

print("\nORDERS INFO")
print(orders.info())