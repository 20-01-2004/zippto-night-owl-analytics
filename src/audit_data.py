
import pandas as pd
from pathlib import Path

folder = Path("data/raw/extracted")
orders = pd.read_csv(folder / "orders.csv")

print("\n========== 1. DUPLICATE CHECK ==========")
print("Duplicate rows:", orders.duplicated().sum())
print("Duplicate order IDs:", orders["order_id"].duplicated().sum())

print("\n========== 2. SOURCE SYSTEM ==========")
print(orders["source_system"].value_counts(dropna=False))

print("\n========== 3. ORDER STATUS ==========")
print(orders["status"].value_counts(dropna=False))

print("\n========== 4. CITY SPELLINGS ==========")
print(orders["city"].value_counts(dropna=False))

print("\n========== 5. TEST ORDERS ==========")
print(orders["is_test"].value_counts(dropna=False))

print("\n========== 6. REFUND CHECK ==========")
print("Negative GMV rows:", (orders["gmv"] < 0).sum())
print("Refunded status rows:",
      (orders["status"] == "REFUNDED").sum())

print("\n========== 7. TIMESTAMP EXAMPLES ==========")
for source, group in orders.groupby("source_system"):
    print("\nSource:", source)
    print(group["created_at"].head(5).to_string(index=False))

print("\n========== 8. STATUS AND GMV ==========")
print(
    orders.groupby("status")["gmv"]
    .agg(["count", "sum", "min", "max"])
)

print("\n========== AUDIT COMPLETE ==========")
