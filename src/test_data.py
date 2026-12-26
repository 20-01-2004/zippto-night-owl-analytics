
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW = BASE_DIR / "data" / "raw" / "extracted"
PROCESSED = BASE_DIR / "data" / "processed"

passed = 0
failed = 0


def check(name, condition):
    global passed, failed

    if condition:
        print(f"PASS: {name}")
        passed += 1
    else:
        print(f"FAIL: {name}")
        failed += 1


print("\n========== DATA VALIDATION TESTS ==========\n")

# Test 1: Required files
required_files = [
    RAW / "orders.csv",
    RAW / "customers.csv",
    RAW / "experiment_assignment.csv",
    RAW / "stores.csv",
    RAW / "cost_sheet.json",
    RAW / "cost_rider_by_hour.csv",
    PROCESSED / "cleaned_orders.csv",
    PROCESSED / "weekly_experiment_results.csv",
    PROCESSED / "weekly_experiment_lift.csv"
]

for file in required_files:
    check(f"File exists: {file.name}", file.exists())

# Load datasets
raw = pd.read_csv(RAW / "orders.csv")
clean = pd.read_csv(PROCESSED / "cleaned_orders.csv")
assignment = pd.read_csv(RAW / "experiment_assignment.csv")

# Test 2: Raw dataset
check("Raw row count is 340249", len(raw) == 340249)

check(
    "Exact duplicate count is 1133",
    raw.duplicated().sum() == 1133
)

check(
    "Repeated order ID rows count is 3702",
    raw.duplicated(subset="order_id").sum() == 3702
)

check(
    "Refund row count is 10128",
    (raw["status"] == "REFUNDED").sum() == 10128
)

# Test 3: UTC timestamp records
legacy = raw[raw["source_system"] == "legacy_pos"]

check(
    "Legacy UTC rows count is 102224",
    len(legacy) == 102224
)

check(
    "All legacy timestamps end in Z",
    legacy["created_at"].astype(str).str.endswith("Z").all()
)

# Test 4: Cleaned dataset
check("Cleaned delivered rows equal 316981", len(clean) == 316981)

check(
    "All cleaned orders have DELIVERED status",
    clean["status"].eq("DELIVERED").all()
)

check(
    "No duplicate order IDs in cleaned data",
    not clean["order_id"].duplicated().any()
)

check(
    "No test orders in cleaned data",
    not clean["is_test"].astype(str).str.lower().isin(
        ["true", "1", "yes"]
    ).any()
)

check(
    "No missing city names",
    clean["city_clean"].notna().all()
)

check(
    "No missing timestamps",
    clean["timestamp_ist"].notna().all()
)

# Test 5: Four city names
expected_cities = {
    "Bengaluru", "Mumbai", "Gurugram", "Hyderabad"
}

check(
    "Exactly four standardized cities",
    set(clean["city_clean"].unique()) == expected_cities
)

# Test 6: Q1, Q3 and Q4
timestamps = pd.to_datetime(
    clean["timestamp_ist"], utc=True
).dt.tz_convert("Asia/Kolkata")

launch = pd.Timestamp(
    "2026-09-28 00:00:00",
    tz="Asia/Kolkata"
)

since_launch = timestamps >= launch

night = since_launch & (timestamps.dt.hour < 4)

check(
    "Q1 total delivered orders",
    len(clean) == 316981
)

check(
    "Q3 delivered orders since launch",
    since_launch.sum() == 173726
)

check(
    "Q3 night orders since launch",
    night.sum() == 29343
)

night_aov = clean.loc[night, "gmv"].mean()

check(
    "Q4 night AOV approximately Rs 475.08",
    abs(night_aov - 475.08) < 0.02
)

# Test 7: Experiment assignments
check(
    "Experiment customers total 42000",
    len(assignment) == 42000
)

check(
    "All experiment customer IDs are unique",
    assignment["customer_id"].nunique() == 42000
)

check(
    "Free delivery group size is 21098",
    (assignment["experiment_group"] == "free_delivery").sum() == 21098
)

check(
    "Control group size is 20902",
    (assignment["experiment_group"] == "control").sum() == 20902
)

# Test 8: Weekly experiment output
weekly = pd.read_csv(
    PROCESSED / "weekly_experiment_results.csv"
)

lift = pd.read_csv(
    PROCESSED / "weekly_experiment_lift.csv"
)

check(
    "Weekly experiment results contain 16 rows",
    len(weekly) == 16
)

check(
    "Weekly experiment lift contains 8 weeks",
    len(lift) == 8
)

# Final summary
print("\n========== TEST SUMMARY ==========")
print("Passed:", passed)
print("Failed:", failed)

if failed == 0:
    print("\nALL DATA VALIDATION TESTS PASSED!")
else:
    print("\nSOME TESTS FAILED. REVIEW THE FAILURES.")
