import numpy as np
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest

import json
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw" / "extracted"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Load original data
orders = pd.read_csv(RAW_DIR / "orders.csv")

# Standardize city names
orders["city"] = orders["city"].str.strip()

city_mapping = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad"
}

orders["city_clean"] = orders["city"].str.lower().map(city_mapping)

# Convert timestamps to IST
orders["timestamp_ist"] = pd.Series(
    pd.NaT, index=orders.index,
    dtype="datetime64[ns, Asia/Kolkata]"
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
    format="mixed", utc=True
)

orders.loc[legacy_mask, "timestamp_ist"] = (
    legacy_times.dt.tz_convert("Asia/Kolkata")
)

# Remove exact and repeated order records
orders = orders.drop_duplicates()
orders = orders.drop_duplicates(
    subset="order_id", keep="first"
)

# Remove test orders
orders = orders[orders["is_test"] == False].copy()

# Q1: Delivered orders after cleaning
delivered = orders[orders["status"] == "DELIVERED"]
print("Q1: Total delivered orders =", len(delivered))

# Q2: Net GMV by city since launch
launch_date = pd.Timestamp(
    "2026-09-28 00:00:00", tz="Asia/Kolkata"
)

since_launch = orders[
    (orders["timestamp_ist"] >= launch_date) &
    (orders["status"].isin(["DELIVERED", "REFUNDED"]))
].copy()

net_gmv = (
    since_launch.groupby("city_clean")["gmv"]
    .sum()
    .sort_values(ascending=False)
)

print("\nQ2: Net GMV by city since launch")
print(net_gmv.round(2).to_string())
print("\nTotal net GMV since launch:")
print(round(net_gmv.sum(), 2))

# Q3: Share of delivered orders that are placed at night

delivered_since_launch = since_launch[
    since_launch["status"] == "DELIVERED"
].copy()

# Night = 00:00 to before 04:00 IST
night_orders = delivered_since_launch[
    delivered_since_launch["timestamp_ist"].dt.hour < 4
]

total_orders = len(delivered_since_launch)
total_night_orders = len(night_orders)

night_share = (
    total_night_orders / total_orders * 100
    if total_orders > 0 else 0
)

print("\nQ3: Night order share")
print("Total delivered orders since launch:", total_orders)
print("Night orders:", total_night_orders)
print("Night order share:", round(night_share, 2), "%")

# Q4: Average Order Value (AOV) - Night vs Day

delivered_since_launch["hour"] = (
    delivered_since_launch["timestamp_ist"].dt.hour
)

night_orders = delivered_since_launch[
    delivered_since_launch["hour"] < 4
]

day_orders = delivered_since_launch[
    delivered_since_launch["hour"] >= 4
]

night_aov = night_orders["gmv"].mean()
day_aov = day_orders["gmv"].mean()

print("\nQ4: Average Order Value (AOV)")
print("Night orders:", len(night_orders))
print("Day orders:", len(day_orders))
print("Night AOV: Rs.", round(night_aov, 2))
print("Day AOV: Rs.", round(day_aov, 2))

# Q5: On-time delivery percentage - Night vs Day

# Night orders: 00:00 to before 04:00
night_on_time = (
    night_orders["delivered_minutes"]
    <= night_orders["promised_minutes"]
)

# Day orders: 04:00 to before 00:00
day_on_time = (
    day_orders["delivered_minutes"]
    <= day_orders["promised_minutes"]
)

night_on_time_pct = night_on_time.mean() * 100
day_on_time_pct = day_on_time.mean() * 100

print("\nQ5: On-time delivery percentage")
print("Night on-time orders:", night_on_time.sum())
print("Night on-time percentage:", round(night_on_time_pct, 2), "%")

print("Day on-time orders:", day_on_time.sum())
print("Day on-time percentage:", round(day_on_time_pct, 2), "%")

# Q6: Contribution Margin per Order - Night vs Day

# Load cost assumptions
with open(RAW_DIR / "cost_sheet.json", "r") as f:
    cost_sheet = json.load(f)

gross_margin = cost_sheet["gross_margin_on_goods"]
packaging_cost = cost_sheet["packaging_cost_per_order"]
night_store_cost = cost_sheet["night_store_cost_per_store_per_night_inr"]

# Load rider cost by hour
rider_costs = pd.read_csv(
    RAW_DIR / "cost_rider_by_hour.csv"
)

rider_cost_map = dict(
    zip(rider_costs["hour"], rider_costs["rider_cost_per_order"])
)

# Separate night and day delivered orders
night_analysis = delivered_since_launch[
    delivered_since_launch["timestamp_ist"].dt.hour < 4
].copy()

day_analysis = delivered_since_launch[
    delivered_since_launch["timestamp_ist"].dt.hour >= 4
].copy()

# Calculate revenue and variable costs
for df in [night_analysis, day_analysis]:
    df["hour"] = df["timestamp_ist"].dt.hour
    df["net_revenue"] = (
        (df["gmv"] - df["discount"]) * gross_margin
        + df["delivery_fee"]
    )
    df["rider_cost"] = df["hour"].map(rider_cost_map)
    df["packaging_cost"] = packaging_cost
    df["base_cm"] = (
        df["net_revenue"]
        - df["rider_cost"]
        - df["packaging_cost"]
    )

# Load store information
stores = pd.read_csv(RAW_DIR / "stores.csv")

stores["city_clean"] = (
    stores["city"].str.strip().str.lower().map(city_mapping)
)

stores["night_enabled_clean"] = (
    stores["night_enabled"]
    .astype(str).str.lower()
    .isin(["true", "1", "yes", "y"])
)

night_stores = stores[
    stores["night_enabled_clean"]
].copy()

# Create every store-night from launch through the final data date.
start_date = pd.Timestamp("2026-09-28").date()
end_date = since_launch["timestamp_ist"].max().date()

night_dates = pd.date_range(
    start=start_date,
    end=end_date,
    freq="D"
).date

store_nights = (
    night_stores[["store_id", "city_clean"]]
    .drop_duplicates()
    .assign(key=1)
    .merge(
        pd.DataFrame({"night_date": night_dates, "key": 1}),
        on="key"
    )
    .drop(columns="key")
)

# Count delivered night orders for every store-night
night_counts = (
    night_analysis.assign(
        night_date=night_analysis["timestamp_ist"].dt.date
    )
    .groupby(["store_id", "night_date"])
    .size()
    .reset_index(name="night_order_count")
)

store_nights = store_nights.merge(
    night_counts,
    on=["store_id", "night_date"],
    how="left"
)

store_nights["night_order_count"] = (
    store_nights["night_order_count"].fillna(0).astype(int)
)

# Apply the full fixed store-night cost, including zero-order nights
store_nights["store_night_cost"] = night_store_cost

store_nights["allocated_per_order"] = 0.0

active_mask = store_nights["night_order_count"] > 0

store_nights.loc[active_mask, "allocated_per_order"] = (
    night_store_cost
    / store_nights.loc[active_mask, "night_order_count"]
)

# Merge active store-night allocation onto night orders
night_analysis["night_date"] = (
    night_analysis["timestamp_ist"].dt.date
)

night_analysis = night_analysis.merge(
    store_nights[
        ["store_id", "night_date", "allocated_per_order"]
    ],
    on=["store_id", "night_date"],
    how="left"
)

night_analysis["allocated_per_order"] = (
    night_analysis["allocated_per_order"].fillna(0)
)

# Find fixed costs for store-nights with zero orders
zero_cost_by_city = (
    store_nights[store_nights["night_order_count"] == 0]
    .groupby("city_clean")["store_night_cost"]
    .sum()
)

city_night_order_counts = night_analysis.groupby(
    "city_clean"
).size()

zero_cost_per_order = (
    zero_cost_by_city / city_night_order_counts
).replace([float("inf"), -float("inf")], 0)

night_analysis["zero_order_overhead_per_order"] = (
    night_analysis["city_clean"]
    .map(zero_cost_per_order)
    .fillna(0)
)

# Fully loaded night contribution margin
night_analysis["night_store_cost_per_order"] = (
    night_analysis["allocated_per_order"]
    + night_analysis["zero_order_overhead_per_order"]
)

night_analysis["contribution_margin"] = (
    night_analysis["base_cm"]
    - night_analysis["night_store_cost_per_order"]
)

# Day orders have no night store cost
day_analysis["night_store_cost_per_order"] = 0

day_analysis["contribution_margin"] = (
    day_analysis["base_cm"]
)

# Q6: Night vs Day summary
night_cm = night_analysis["contribution_margin"].mean()
day_cm = day_analysis["contribution_margin"].mean()

print("\nQ6: Contribution Margin per Order")
print("Night CM per order: Rs.", round(night_cm, 2))
print("Day CM per order: Rs.", round(day_cm, 2))

print("\nTotal night store cost:")
print("Rs.", round(store_nights["store_night_cost"].sum(), 2))

print(
    "Zero-order store-night costs: Rs.",
    round(
        store_nights.loc[
            store_nights["night_order_count"] == 0,
            "store_night_cost"
        ].sum(),
        2
    )
)

# Unit economics by city and time period
night_analysis["period"] = "Night"
day_analysis["period"] = "Day"

unit_economics = pd.concat(
    [night_analysis, day_analysis],
    ignore_index=True
)

summary = unit_economics.groupby(
    ["city_clean", "period"]
).agg(
    orders=("order_id", "count"),
    avg_net_revenue=("net_revenue", "mean"),
    avg_rider_cost=("rider_cost", "mean"),
    avg_packaging_cost=("packaging_cost", "mean"),
    avg_night_store_cost=("night_store_cost_per_order", "mean"),
    avg_contribution_margin=("contribution_margin", "mean")
).round(2)

print("\nQ6: Contribution Margin by City and Period")
print(summary.to_string())
# Q7: City with the most negative night contribution margin

city_night_cm = (
    night_analysis.groupby("city_clean")
    .agg(
        night_orders=("order_id", "count"),
        avg_night_cm=("contribution_margin", "mean")
    )
    .sort_values("avg_night_cm")
)

print("\nQ7: City with the most negative night CM per order")
print(city_night_cm.round(2).to_string())

worst_city = city_night_cm.index[0]
worst_cm = city_night_cm.iloc[0]["avg_night_cm"]

print("\nMost negative city:", worst_city)
print("Night CM per order: Rs.", round(worst_cm, 2))

# Q8: Night repeat customer rate

# Count night orders for each customer
night_orders_per_customer = (
    night_analysis.groupby("customer_id")
    .size()
)

# Customers with at least one night order
total_night_customers = len(night_orders_per_customer)

# Customers with two or more night orders
repeat_night_customers = (
    night_orders_per_customer >= 2
).sum()

# Calculate repeat rate
night_repeat_rate = (
    repeat_night_customers / total_night_customers * 100
    if total_night_customers > 0 else 0
)

print("\nQ8: Night Repeat Customer Rate")
print("Customers with at least one night order:", total_night_customers)
print("Customers with 2 or more night orders:", repeat_night_customers)
print("Night repeat customer rate:", round(night_repeat_rate, 2), "%")

# Q9: Refund rate - Night vs Day

# Identify night and day using IST timestamps
night_mask = since_launch["timestamp_ist"].dt.hour < 4
day_mask = since_launch["timestamp_ist"].dt.hour >= 4

# Night and day delivered GMV
night_delivered_gmv = since_launch.loc[
    night_mask & (since_launch["status"] == "DELIVERED"),
    "gmv"
].sum()

day_delivered_gmv = since_launch.loc[
    day_mask & (since_launch["status"] == "DELIVERED"),
    "gmv"
].sum()

# Night and day refunded GMV
night_refunded_gmv = abs(
    since_launch.loc[
        night_mask & (since_launch["status"] == "REFUNDED"),
        "gmv"
    ].sum()
)

day_refunded_gmv = abs(
    since_launch.loc[
        day_mask & (since_launch["status"] == "REFUNDED"),
        "gmv"
    ].sum()
)

# Calculate refund rates
night_refund_rate = (
    night_refunded_gmv / night_delivered_gmv * 100
    if night_delivered_gmv > 0 else 0
)

day_refund_rate = (
    day_refunded_gmv / day_delivered_gmv * 100
    if day_delivered_gmv > 0 else 0
)

print("\nQ9: Refund Rate")
print("Night delivered GMV: Rs.", round(night_delivered_gmv, 2))
print("Night refunded GMV: Rs.", round(night_refunded_gmv, 2))
print("Night refund rate:", round(night_refund_rate, 2), "%")

print("\nDay delivered GMV: Rs.", round(day_delivered_gmv, 2))
print("Day refunded GMV: Rs.", round(day_refunded_gmv, 2))
print("Day refund rate:", round(day_refund_rate, 2), "%")

# Q12: Free-delivery experiment

# Load experiment assignments
assignment = pd.read_csv(
    RAW_DIR / "experiment_assignment.csv",
    dtype={"customer_id": "string"}
)

assignment["customer_id"] = (
    assignment["customer_id"].str.strip()
)

assignment["assigned_at_date"] = (
    pd.to_datetime(assignment["assigned_at"]).dt.date
)

# Check for duplicate customer assignments
print("\nQ12: Experiment data validation")
print("Total assigned customers:", len(assignment))
print("Unique assigned customers:", assignment["customer_id"].nunique())
print("\nGroup sizes:")
print(assignment["experiment_group"].value_counts().to_string())

# Prepare delivered orders since launch
experiment_orders = delivered_since_launch.copy()

experiment_orders["customer_id"] = (
    experiment_orders["customer_id"].astype("string").str.strip()
)

# Attach experiment group to each customer's orders
experiment_orders = experiment_orders.merge(
    assignment[
        ["customer_id", "experiment_group", "assigned_at_date"]
    ],
    on="customer_id",
    how="inner",
    validate="many_to_one"
)

# Keep orders on or after the assignment date
experiment_orders = experiment_orders[
    experiment_orders["timestamp_ist"].dt.date
    >= experiment_orders["assigned_at_date"]
].copy()

# Identify night orders (00:00 to before 04:00 IST)
experiment_night_orders = experiment_orders[
    experiment_orders["timestamp_ist"].dt.hour < 4
].copy()

# Count night orders for each assigned customer
customer_night_counts = (
    experiment_night_orders.groupby("customer_id")
    .size()
    .reset_index(name="night_orders")
)

# Include all assigned customers, including those with zero orders
experiment_users = assignment.merge(
    customer_night_counts,
    on="customer_id",
    how="left",
    validate="one_to_one"
)

experiment_users["night_orders"] = (
    experiment_users["night_orders"].fillna(0).astype(int)
)

# Summarize results by experiment group
experiment_summary = experiment_users.groupby(
    "experiment_group"
).agg(
    assigned_users=("customer_id", "count"),
    total_night_orders=("night_orders", "sum"),
    night_orders_per_assigned_user=("night_orders", "mean"),
    users_with_night_orders=(
        "night_orders",
        lambda x: (x > 0).sum()
    )
)

print("\nQ12: Night orders per assigned user")
print(experiment_summary.round(4).to_string())

# Calculate percentage lift
free_delivery_rate = experiment_summary.loc[
    "free_delivery", "night_orders_per_assigned_user"
]

control_rate = experiment_summary.loc[
    "control", "night_orders_per_assigned_user"
]

lift = (
    (free_delivery_rate - control_rate) / control_rate * 100
    if control_rate > 0 else float("nan")
)

print("\nFree delivery:", round(free_delivery_rate, 4))
print("Control:", round(control_rate, 4))
print("Percentage lift:", round(lift, 2), "%")

# Q12 validation: Orders on the assignment date

assignment_date = pd.Timestamp("2026-09-28").date()

same_day_orders = experiment_night_orders[
    experiment_night_orders["timestamp_ist"].dt.date
    == assignment_date
]

print("\nNight orders on assignment date (28 September)")
print(
    same_day_orders.groupby("experiment_group")
    .agg(
        orders=("order_id", "count"),
        customers=("customer_id", "nunique")
    )
    .to_string()
)

# Sensitivity analysis: exclude assignment date
post_assignment_night = experiment_night_orders[
    experiment_night_orders["timestamp_ist"].dt.date
    > assignment_date
]

post_assignment_counts = (
    post_assignment_night.groupby("experiment_group").size()
)

group_sizes = assignment["experiment_group"].value_counts()

free_rate = (
    post_assignment_counts.get("free_delivery", 0)
    / group_sizes["free_delivery"]
)

control_rate = (
    post_assignment_counts.get("control", 0)
    / group_sizes["control"]
)

print("\nQ12 sensitivity analysis (excluding 28 September)")
print("Free delivery:", round(free_rate, 4))
print("Control:", round(control_rate, 4))
print(
    "Lift:",
    round((free_rate / control_rate - 1) * 100, 2)
    if control_rate > 0 else "N/A",
    "%"
)

# M4: Experiment statistical evaluation
# Exclude assignment date because exact assignment time is unavailable.

assignment["customer_id"] = (
    assignment["customer_id"].astype("string").str.strip()
)

night_analysis["customer_id"] = (
    night_analysis["customer_id"].astype("string").str.strip()
)

assignment_date = pd.Timestamp("2026-09-28").date()

post_night = night_analysis[
    night_analysis["timestamp_ist"].dt.date > assignment_date
].copy()

post_night = post_night.merge(
    assignment[["customer_id", "experiment_group"]],
    on="customer_id",
    how="inner",
    validate="many_to_one"
)

# Count orders and contribution margin per customer
customer_metrics = (
    post_night.groupby("customer_id")
    .agg(
        night_orders=("order_id", "count"),
        night_gmv=("gmv", "sum"),
        night_cm=("contribution_margin", "sum")
    )
    .reset_index()
)

# Include all assigned users, even those with zero orders
user_level = assignment[
    ["customer_id", "experiment_group"]
].merge(
    customer_metrics,
    on="customer_id",
    how="left"
)

user_level[["night_orders", "night_gmv", "night_cm"]] = (
    user_level[["night_orders", "night_gmv", "night_cm"]]
    .fillna(0)
)

# Group-level business metrics
group_results = user_level.groupby("experiment_group").agg(
    assigned_users=("customer_id", "count"),
    users_with_night_orders=(
        "night_orders", lambda x: (x > 0).sum()
    ),
    total_night_orders=("night_orders", "sum"),
    night_orders_per_user=("night_orders", "mean"),
    total_night_gmv=("night_gmv", "sum"),
    total_night_cm=("night_cm", "sum"),
    cm_per_assigned_user=("night_cm", "mean")
)

group_results["conversion_pct"] = (
    group_results["users_with_night_orders"]
    / group_results["assigned_users"] * 100
)

group_results["night_aov"] = (
    group_results["total_night_gmv"]
    / group_results["total_night_orders"]
)

group_results["cm_per_night_order"] = (
    group_results["total_night_cm"]
    / group_results["total_night_orders"]
)

print("\nExperiment business metrics:")
print(group_results.round(4).to_string())

# Primary outcome: night orders per assigned user
free = user_level.loc[
    user_level["experiment_group"] == "free_delivery",
    "night_orders"
].to_numpy()

control = user_level.loc[
    user_level["experiment_group"] == "control",
    "night_orders"
].to_numpy()

observed_difference = free.mean() - control.mean()

# Welch two-sample t-test
test = stats.ttest_ind(
    free, control, equal_var=False
)

# Bootstrap 95% confidence interval
rng = np.random.default_rng(42)
bootstrap_differences = []

for _ in range(2000):
    free_sample = rng.choice(
        free, size=len(free), replace=True
    )
    control_sample = rng.choice(
        control, size=len(control), replace=True
    )

    bootstrap_differences.append(
        free_sample.mean() - control_sample.mean()
    )

ci_lower, ci_upper = np.percentile(
    bootstrap_differences, [2.5, 97.5]
)

lift = control.mean()
relative_lift = (
    observed_difference / lift * 100 if lift > 0 else 0
)

print("\nExperiment statistical test:")
print("Free delivery mean:", round(free.mean(), 4))
print("Control mean:", round(control.mean(), 4))
print("Absolute difference:", round(observed_difference, 4))
print("Relative lift:", round(relative_lift, 2), "%")
print("Welch t-test p-value:", test.pvalue)
print(
    "Bootstrap 95% CI for difference:",
    round(ci_lower, 4), "to", round(ci_upper, 4)
)

# Conversion significance test
free_users = int(
    group_results.loc["free_delivery", "users_with_night_orders"]
)
control_users = int(
    group_results.loc["control", "users_with_night_orders"]
)



# Conversion significance test

free_users = int(
    group_results.loc["free_delivery", "users_with_night_orders"]
)

control_users = int(
    group_results.loc["control", "users_with_night_orders"]
)

n_free = int(
    group_results.loc["free_delivery", "assigned_users"]
)

n_control = int(
    group_results.loc["control", "assigned_users"]
)

z_stat, conversion_p = proportions_ztest(
    count=[free_users, control_users],
    nobs=[n_free, n_control]
)

free_conversion = free_users / n_free
control_conversion = control_users / n_control

print("\nConversion statistical test:")
print("Free delivery conversion:", round(free_conversion * 100, 2), "%")
print("Control conversion:", round(control_conversion * 100, 2), "%")
print("Z statistic:", round(z_stat, 4))
print("Conversion p-value:", round(conversion_p, 4))

# M4: Weekly experiment analysis - novelty effect

# Exclude assignment date because exact assignment time is unavailable
measurement_start = pd.Timestamp("2026-09-29")
analysis_end = delivered_since_launch["timestamp_ist"].max().date()

# Use night orders after assignment date
weekly_orders = post_night.copy()

# Convert order dates and assign experiment weeks
weekly_orders["order_date"] = pd.to_datetime(
    weekly_orders["timestamp_ist"].dt.date
)

weekly_orders["experiment_week"] = (
    (weekly_orders["order_date"] - measurement_start).dt.days // 7
) + 1

# Find the number of observed weeks
total_weeks = (
    (pd.Timestamp(analysis_end) - measurement_start).days // 7
) + 1

weeks = pd.DataFrame({
    "experiment_week": range(1, total_weeks + 1)
})

# Include every assigned customer in every week,
# even customers who placed zero night orders.
all_user_weeks = assignment[
    ["customer_id", "experiment_group"]
].merge(weeks, how="cross")

# Count weekly night orders per customer
weekly_customer_counts = (
    weekly_orders.groupby(
        ["customer_id", "experiment_group", "experiment_week"]
    )
    .size()
    .reset_index(name="night_orders")
)

all_user_weeks = all_user_weeks.merge(
    weekly_customer_counts,
    on=["customer_id", "experiment_group", "experiment_week"],
    how="left"
)

all_user_weeks["night_orders"] = (
    all_user_weeks["night_orders"].fillna(0)
)

# Weekly customer-level summary
weekly_summary = all_user_weeks.groupby(
    ["experiment_group", "experiment_week"]
).agg(
    assigned_users=("customer_id", "count"),
    customers_with_orders=(
        "night_orders", lambda x: (x > 0).sum()
    ),
    total_night_orders=("night_orders", "sum"),
    orders_per_assigned_user=("night_orders", "mean")
).reset_index()

# Calculate week start and observed days
weekly_summary["week_start"] = (
    measurement_start
    + pd.to_timedelta(
        (weekly_summary["experiment_week"] - 1) * 7,
        unit="D"
    )
)

weekly_summary["days_observed"] = weekly_summary[
    "week_start"
].apply(
    lambda x: min(7, (pd.Timestamp(analysis_end) - x).days + 1)
)

# Normalize order frequency for the partial final week
weekly_summary["orders_per_user_per_7_days"] = (
    weekly_summary["orders_per_assigned_user"]
    * 7 / weekly_summary["days_observed"]
)

weekly_summary["conversion_pct"] = (
    weekly_summary["customers_with_orders"]
    / weekly_summary["assigned_users"] * 100
)

# Weekly GMV and contribution margin
weekly_financials = weekly_orders.groupby(
    ["experiment_group", "experiment_week"]
).agg(
    total_gmv=("gmv", "sum"),
    total_cm=("contribution_margin", "sum")
).reset_index()

weekly_summary = weekly_summary.merge(
    weekly_financials,
    on=["experiment_group", "experiment_week"],
    how="left"
)

weekly_summary["night_aov"] = (
    weekly_summary["total_gmv"]
    / weekly_summary["total_night_orders"]
)

weekly_summary["cm_per_order"] = (
    weekly_summary["total_cm"]
    / weekly_summary["total_night_orders"]
)

print("\nM4: Weekly experiment results")
print(
    weekly_summary[
        [
            "experiment_group",
            "experiment_week",
            "week_start",
            "days_observed",
            "total_night_orders",
            "orders_per_user_per_7_days",
            "conversion_pct",
            "night_aov",
            "cm_per_order"
        ]
    ].round(3).to_string(index=False)
)

# Compare treatment and control frequency by week
weekly_comparison = weekly_summary.pivot(
    index="experiment_week",
    columns="experiment_group",
    values="orders_per_user_per_7_days"
)

weekly_comparison["lift_pct"] = (
    (
        weekly_comparison["free_delivery"]
        / weekly_comparison["control"] - 1
    ) * 100
)

print("\nWeekly free-delivery lift:")
print(weekly_comparison.round(3).to_string())
# Save weekly experiment results

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

weekly_summary.to_csv(
    PROCESSED_DIR / "weekly_experiment_results.csv",
    index=False
)

weekly_comparison.reset_index().to_csv(
    PROCESSED_DIR / "weekly_experiment_lift.csv",
    index=False
)

print("\nWeekly experiment files saved successfully!")
print("Saved in:", PROCESSED_DIR)