
import pandas as pd
from pathlib import Path

folder = Path("data/raw/extracted")
orders = pd.read_csv(folder / "orders.csv")

# 1. Repeated order IDs
repeated = orders[
    orders.duplicated("order_id", keep=False)
].copy()

print("\n========== REPEATED ORDER IDS ==========")
print("Rows belonging to repeated IDs:", len(repeated))
print("Number of repeated IDs:", repeated["order_id"].nunique())

# 2. Status and GMV checks
print("\n========== STATUS ANALYSIS ==========")
print(repeated.groupby("status").size())

print("\nIDs with multiple statuses:")
print((repeated.groupby("order_id")["status"].nunique() > 1).sum())

print("\nIDs with different GMV values:")
print((repeated.groupby("order_id")["gmv"].nunique() > 1).sum())

# 3. Exact duplicate check
print("\n========== EXACT DUPLICATES ==========")
print("Rows involved:", orders.duplicated(keep=False).sum())
print("Extra rows:", orders.duplicated().sum())

# 4. City dimension check
print("\n========== CITY DIMENSION ==========")
stores = pd.read_csv(folder / "stores.csv")
customers = pd.read_csv(folder / "customers.csv")

print("Store cities:", sorted(stores["city"].unique()))
print("Customer cities:", sorted(customers["city"].unique()))

# 5. Normalize timestamps for comparison

# 5. Normalize timestamps correctly
print("\n========== CROSS-SYSTEM DUPLICATE CHECK ==========")

# Start with an empty IST timestamp column
repeated["timestamp_ist"] = pd.Series(
    pd.NaT,
    index=repeated.index,
    dtype="datetime64[ns, Asia/Kolkata]"
)

# App timestamps are already IST
app_mask = repeated["source_system"] == "app"

app_times = pd.to_datetime(
    repeated.loc[app_mask, "created_at"],
    format="mixed"
)

repeated.loc[app_mask, "timestamp_ist"] = (
    app_times.dt.tz_localize("Asia/Kolkata")
)

# Legacy POS timestamps are UTC
legacy_mask = repeated["source_system"] == "legacy_pos"

legacy_times = pd.to_datetime(
    repeated.loc[legacy_mask, "created_at"],
    format="mixed",
    utc=True
)

repeated.loc[legacy_mask, "timestamp_ist"] = (
    legacy_times.dt.tz_convert("Asia/Kolkata")
)

# Standardize city spellings
city_mapping = {
    "bombay": "Mumbai",
    "mumbai": "Mumbai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",
    "gurgaon": "Gurugram",
    "gurugram": "Gurugram",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad"
}

repeated["city_clean"] = (
    repeated["city"].str.strip().str.lower().map(city_mapping)
)

comparison_columns = [
    "customer_id",
    "store_id",
    "rider_id",
    "city_clean",
    "timestamp_ist",
    "status",
    "gmv",
    "discount",
    "delivery_fee",
    "promised_minutes",
    "delivered_minutes",
    "is_test"
]

different = repeated.groupby("order_id")[comparison_columns].nunique(
    dropna=False
)

print("\nDifferences by field:")
print((different > 1).sum())

print("\nSample normalized records:")
print(
    repeated[
        ["order_id", "source_system", "created_at",
         "timestamp_ist", "city", "city_clean"]
    ].head(12).to_string(index=False)
)

