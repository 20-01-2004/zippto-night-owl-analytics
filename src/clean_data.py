
import pandas as pd
from pathlib import Path

# File paths
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw" / "extracted"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load data
orders = pd.read_csv(RAW_DIR / "orders.csv")

print("Raw rows:", len(orders))

# 1. Remove exact duplicate rows
orders = orders.drop_duplicates()

# 2. Standardize city names
city_mapping = {
    "Bengaluru": "Bengaluru",
    "bengaluru": "Bengaluru",
    "Bangalore": "Bengaluru",
    "BLR": "Bengaluru",
    "Mumbai": "Mumbai",
    "mumbai": "Mumbai",
    "Bombay": "Mumbai",
    "Gurugram": "Gurugram",
    "gurugram": "Gurugram",
    "Gurgaon": "Gurugram",
    "Hyderabad": "Hyderabad",
    "hyderabad": "Hyderabad",
    "Hyd": "Hyderabad"
}

orders["city"] = orders["city"].str.strip()
orders["city_clean"] = orders["city"].map(city_mapping)

# 3. Convert timestamps correctly to IST
orders["timestamp_ist"] = pd.Series(
    pd.NaT, index=orders.index, dtype="datetime64[ns, Asia/Kolkata]"
)

app_mask = orders["source_system"] == "app"
legacy_mask = orders["source_system"] == "legacy_pos"

app_times = pd.to_datetime(
    orders.loc[app_mask, "created_at"], format="mixed"
)

orders.loc[app_mask, "timestamp_ist"] = (
    app_times.dt.tz_localize("Asia/Kolkata")
)

legacy_times = pd.to_datetime(
    orders.loc[legacy_mask, "created_at"],
    format="mixed",
    utc=True
)

orders.loc[legacy_mask, "timestamp_ist"] = (
    legacy_times.dt.tz_convert("Asia/Kolkata")
)

# 4. Remove repeated order IDs
# Previous audit confirmed all important fields match after normalization.
orders = orders.drop_duplicates(subset="order_id", keep="first")

# 5. Remove test orders
orders = orders[orders["is_test"] == False].copy()

# 6. Keep delivered orders for order-level analysis
delivered = orders[orders["status"] == "DELIVERED"].copy()

# 7. Save cleaned data
output_file = OUTPUT_DIR / "cleaned_orders.csv"
delivered.to_csv(output_file, index=False)

print("\nCleaning completed!")
print("Rows after exact duplicate removal and order ID deduplication:", len(orders))
print("Delivered orders:", len(delivered))
print("Missing city mappings:", orders["city_clean"].isna().sum())
print("Missing IST timestamps:", orders["timestamp_ist"].isna().sum())
print("Saved to:", output_file)
