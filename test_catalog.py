
from catalog.catalog_loader import load_catalog

catalog = load_catalog()

print("Catalog loaded successfully!")

print("Tables:", list(catalog["tables"].keys()))
print("Metrics:", list(catalog["metrics"].keys()))
print("Dimensions:", list(catalog["dimensions"].keys()))
print("Filters:", list(catalog["filters"].keys()))
