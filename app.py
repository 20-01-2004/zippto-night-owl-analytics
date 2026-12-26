from pathlib import Path
import json

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Zippto Night Owl Analytics",
    page_icon="🌙",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw" / "extracted"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
DATA_FILE = PROCESSED_DIR / "cleaned_orders.csv"

LAUNCH_DATE = pd.Timestamp(
    "2026-09-28 00:00:00",
    tz="Asia/Kolkata"
)

CITY_MAPPING = {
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


# ==================================================
# 2. LOAD DATA AND CALCULATE CONTRIBUTION MARGIN
# ==================================================

@st.cache_data
def load_data():

    orders = pd.read_csv(DATA_FILE)

    orders["timestamp_ist"] = pd.to_datetime(
        orders["timestamp_ist"],
        utc=True
    ).dt.tz_convert("Asia/Kolkata")

    orders["store_id"] = orders["store_id"].astype(str)
    orders["customer_id"] = orders["customer_id"].astype(str)

    orders["hour"] = orders["timestamp_ist"].dt.hour
    orders["date"] = orders["timestamp_ist"].dt.date

    orders["period"] = np.where(
        orders["hour"] < 4, "Night", "Day"
    )

    orders["week"] = (
        orders["timestamp_ist"].dt.strftime("%G-W%V")
    )

    # Attach experiment group
    assignment = pd.read_csv(
        RAW_DIR / "experiment_assignment.csv",
        dtype={"customer_id": "string"}
    )

    assignment["customer_id"] = (
        assignment["customer_id"].str.strip()
    )

    orders = orders.merge(
        assignment[["customer_id", "experiment_group"]],
        on="customer_id",
        how="left",
        validate="many_to_one"
    )

    orders["experiment_group"] = (
        orders["experiment_group"].fillna("Unassigned")
    )

    # Load cost assumptions
    with open(RAW_DIR / "cost_sheet.json", encoding="utf-8") as f:
        costs = json.load(f)

    rider_costs = pd.read_csv(
        RAW_DIR / "cost_rider_by_hour.csv"
    )

    rider_map = dict(
        zip(
            rider_costs["hour"],
            rider_costs["rider_cost_per_order"]
        )
    )

    # Net revenue and variable costs
    orders["net_revenue"] = (
        (orders["gmv"] - orders["discount"])
        * costs["gross_margin_on_goods"]
        + orders["delivery_fee"]
    )

    orders["rider_cost"] = orders["hour"].map(rider_map)
    orders["packaging_cost"] = costs["packaging_cost_per_order"]

    orders["base_cm"] = (
        orders["net_revenue"]
        - orders["rider_cost"]
        - orders["packaging_cost"]
    )

    orders["night_store_cost_per_order"] = 0.0

    # Night-enabled stores
    stores = pd.read_csv(RAW_DIR / "stores.csv")

    stores["store_id"] = stores["store_id"].astype(str)

    stores["city_clean"] = (
        stores["city"].str.strip().str.lower()
        .map(CITY_MAPPING)
    )

    enabled = (
        stores["night_enabled"]
        .astype(str).str.strip().str.lower()
        .isin(["true", "1", "yes", "y"])
    )

    night_stores = stores[enabled][
        ["store_id", "city_clean"]
    ].drop_duplicates()

    fixed_cost = costs[
        "night_store_cost_per_store_per_night_inr"
    ]

    final_date = orders["timestamp_ist"].max().date()

    night_dates = pd.date_range(
        start=LAUNCH_DATE.date(),
        end=final_date,
        freq="D"
    ).date

    # Every enabled store-night, including zero-order nights
    store_nights = (
        night_stores.assign(key=1)
        .merge(
            pd.DataFrame({
                "night_date": night_dates,
                "key": 1
            }),
            on="key"
        )
        .drop(columns="key")
    )

    night_orders = orders[
        orders["period"] == "Night"
    ].copy()

    night_orders["night_date"] = (
        night_orders["timestamp_ist"].dt.date
    )

    night_counts = (
        night_orders.groupby(["store_id", "night_date"])
        .size()
        .reset_index(name="night_order_count")
    )

    store_nights = store_nights.merge(
        night_counts,
        on=["store_id", "night_date"],
        how="left"
    )

    store_nights["night_order_count"] = (
        store_nights["night_order_count"].fillna(0)
    )

    store_nights["allocated_cost"] = np.where(
        store_nights["night_order_count"] > 0,
        fixed_cost / store_nights["night_order_count"].replace(0, np.nan),
        0
    )

    # Allocate costs for enabled store-nights with orders
    night_orders = night_orders.merge(
        store_nights[
            ["store_id", "night_date", "allocated_cost"]
        ],
        on=["store_id", "night_date"],
        how="left"
    )

    night_orders["allocated_cost"] = (
        night_orders["allocated_cost"].fillna(0)
    )

    # Allocate zero-order store-night costs by city
    zero_cost_by_city = (
        store_nights[
            store_nights["night_order_count"] == 0
        ]
        .groupby("city_clean").size()
        * fixed_cost
    )

    city_order_counts = night_orders.groupby(
        "city_clean"
    ).size()

    zero_overhead = (
        zero_cost_by_city / city_order_counts
    ).replace([np.inf, -np.inf], 0).fillna(0)

    night_orders["zero_order_overhead"] = (
        night_orders["city_clean"]
        .map(zero_overhead)
        .fillna(0)
    )

    night_orders["night_store_cost_per_order"] = (
        night_orders["allocated_cost"]
        + night_orders["zero_order_overhead"]
    )

    # Attach fully loaded night costs to the full dataset
    cost_lookup = night_orders[
        ["order_id", "night_store_cost_per_order"]
    ]

    orders = orders.merge(
        cost_lookup,
        on="order_id",
        how="left",
        suffixes=("", "_allocated"),
        validate="one_to_one"
    )

    # Use allocated cost for night orders, zero for day orders
    orders["night_store_cost_per_order"] = (
        orders["night_store_cost_per_order_allocated"]
        .fillna(0)
    )

    orders["contribution_margin"] = (
        orders["base_cm"]
        - orders["night_store_cost_per_order"]
    )

    return orders


# ==================================================
# 3. LOAD DASHBOARD
# ==================================================

st.title("🌙 Zippto Night Owl Analytics")

st.caption(
    "Business Performance | Night Operations | "
    "Unit Economics | Customer Behaviour | Experiment Analysis"
)

st.divider()

try:
    orders = load_data()

except Exception as error:
    st.error(f"Unable to load dashboard data: {error}")
    st.stop()


# ==================================================
# 4. SIDEBAR FILTERS
# ==================================================

st.sidebar.title("🔎 Dashboard Filters")

cities = sorted(orders["city_clean"].dropna().unique())
weeks = sorted(orders["week"].unique())
groups = sorted(orders["experiment_group"].unique())

min_date = orders["date"].min()
max_date = orders["date"].max()

with st.sidebar.form("dashboard_filters"):

    selected_cities = st.multiselect(
        "Select Cities",
        cities,
        default=cities
    )

    selected_periods = st.multiselect(
        "Select Hour Band",
        ["Night", "Day"],
        default=["Night", "Day"]
    )

    date_range = st.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        format="YYYY-MM-DD"
    )

    selected_weeks = st.multiselect(
        "Select Week",
        weeks,
        default=weeks
    )

    selected_groups = st.multiselect(
        "Experiment Group",
        groups,
        default=groups
    )

    apply_filters = st.form_submit_button(
        "🔄 Apply Filters",
        use_container_width=True
    )


# ==================================================
# 5. VALIDATE FILTERS
# ==================================================

if not isinstance(date_range, (tuple, list)) or len(date_range) != 2:
    st.info("Please select both start date and end date.")
    st.stop()

start_date, end_date = date_range

if start_date > end_date:
    st.error("Start date cannot be after end date.")
    st.stop()


# ==================================================
# 6. APPLY FILTERS
# ==================================================

filtered = orders[
    orders["city_clean"].isin(selected_cities)
    & orders["period"].isin(selected_periods)
    & orders["week"].isin(selected_weeks)
    & orders["experiment_group"].isin(selected_groups)
    & (orders["date"] >= start_date)
    & (orders["date"] <= end_date)
].copy()

if filtered.empty:
    st.warning("No orders match the selected filters.")
    st.stop()

night = filtered[filtered["period"] == "Night"]
day = filtered[filtered["period"] == "Day"]


# ==================================================
# 7. CALCULATE KPI METRICS
# ==================================================

total_orders = len(filtered)

night_share = (
    len(night) / total_orders * 100
    if total_orders else 0
)

average_gmv = filtered["gmv"].mean()

night_aov = night["gmv"].mean() if not night.empty else 0
day_aov = day["gmv"].mean() if not day.empty else 0

cm_per_order = filtered["contribution_margin"].mean()

customer_counts = filtered.groupby("customer_id").size()

repeat_rate = (
    (customer_counts >= 2).sum() / len(customer_counts) * 100
    if len(customer_counts) else 0
)

on_time = (
    filtered["delivered_minutes"]
    <= filtered["promised_minutes"]
)

on_time_rate = on_time.mean() * 100

night_cm = (
    night["contribution_margin"].mean()
    if not night.empty else 0
)

day_cm = (
    day["contribution_margin"].mean()
    if not day.empty else 0
)


# ==================================================
# 8. KPI CARDS
# ==================================================

st.subheader("📊 Business Performance Overview")

c1, c2, c3 = st.columns(3)

c1.metric("Delivered Orders", f"{total_orders:,}")
c2.metric("Night Order Share", f"{night_share:.2f}%")
c3.metric("Average GMV (₹)", f"₹{average_gmv:,.2f}")

c4, c5, c6 = st.columns(3)

c4.metric("Contribution Margin / Order", f"₹{cm_per_order:,.2f}")
c5.metric("Repeat Customer Rate", f"{repeat_rate:.2f}%")
c6.metric("On-Time Delivery", f"{on_time_rate:.2f}%")

st.divider()

c7, c8, c9 = st.columns(3)

c7.metric("Night AOV", f"₹{night_aov:,.2f}")
c8.metric("Day AOV", f"₹{day_aov:,.2f}")
c9.metric("Night Contribution Margin", f"₹{night_cm:,.2f}")


# ==================================================
# 9. CITY PERFORMANCE
# ==================================================

st.divider()
st.subheader("🏙️ Delivered Orders by City")

city_summary = (
    filtered.groupby("city_clean")
    .agg(
        Orders=("order_id", "count"),
        Average_GMV=("gmv", "mean"),
        Average_CM=("contribution_margin", "mean")
    )
    .reset_index()
)

fig1 = px.bar(
    city_summary,
    x="city_clean",
    y="Orders",
    color="city_clean",
    title="City-wise Delivered Orders",
    labels={"city_clean": "City"}
)

st.plotly_chart(fig1, use_container_width=True)


# ==================================================
# 10. NIGHT VS DAY PERFORMANCE
# ==================================================

st.subheader("🌙 Night vs Day Performance")

period_summary = (
    filtered.groupby("period")
    .agg(
        Orders=("order_id", "count"),
        **{
            "Average GMV (₹)": ("gmv", "mean"),
            "Average CM (₹)": ("contribution_margin", "mean")
        }
    )
    .reindex(["Night", "Day"])
    .dropna(how="all")
    .reset_index()
)

left, right = st.columns(2)

with left:
    fig2 = px.bar(
        period_summary,
        x="period",
        y="Orders",
        color="period",
        title="Night vs Day Orders"
    )
    st.plotly_chart(fig2, use_container_width=True)

with right:
    fig3 = px.bar(
        period_summary,
        x="period",
        y="Average GMV (₹)",
        color="period",
        title="Average GMV (₹) - Night vs Day"
    )
    st.plotly_chart(fig3, use_container_width=True)

st.dataframe(
    period_summary.round(2),
    use_container_width=True,
    hide_index=True
)


# ==================================================
# 11. CONTRIBUTION MARGIN ANALYSIS
# ==================================================

st.subheader("💰 Contribution Margin Analysis")

margin_city = (
    filtered.groupby(["city_clean", "period"])
    ["contribution_margin"]
    .mean()
    .reset_index()
)

fig4 = px.bar(
    margin_city,
    x="city_clean",
    y="contribution_margin",
    color="period",
    barmode="group",
    title="Average Contribution Margin by City and Period",
    labels={
        "city_clean": "City",
        "contribution_margin": "CM per Order (₹)"
    }
)

st.plotly_chart(fig4, use_container_width=True)


# ==================================================
# 12. REPEAT CUSTOMER AND DELIVERY PERFORMANCE
# ==================================================

st.subheader("👥 Customer and Delivery Performance")

left, right = st.columns(2)

with left:
    customer_summary = pd.DataFrame({
        "Customer Type": ["Repeat", "Single Order"],
        "Customers": [
            int((customer_counts >= 2).sum()),
            int((customer_counts == 1).sum())
        ]
    })

    fig5 = px.pie(
        customer_summary,
        names="Customer Type",
        values="Customers",
        title="Repeat vs Single-Order Customers"
    )

    st.plotly_chart(fig5, use_container_width=True)

with right:
    delivery_summary = (
        filtered.assign(
            on_time=(
                filtered["delivered_minutes"]
                <= filtered["promised_minutes"]
            )
        )
        .groupby("period")["on_time"]
        .mean()
        .mul(100)
        .reset_index(name="On-Time Percentage")
    )

    fig6 = px.bar(
        delivery_summary,
        x="period",
        y="On-Time Percentage",
        color="period",
        title="On-Time Delivery by Hour Band"
    )

    st.plotly_chart(fig6, use_container_width=True)


# ==================================================
# 13. EXPERIMENT GROUP PERFORMANCE
# ==================================================

st.subheader("🧪 Free-Delivery Experiment")

experiment_data = filtered[
    filtered["experiment_group"].isin(
        ["control", "free_delivery"]
    )
]

if not experiment_data.empty:

    experiment_summary = (
        experiment_data.groupby("experiment_group")
        .agg(
            Delivered_Orders=("order_id", "count"),
            Unique_Customers=("customer_id", "nunique"),
            Average_GMV=("gmv", "mean"),
            Average_CM=("contribution_margin", "mean")
        )
        .reset_index()
    )

    fig7 = px.bar(
        experiment_summary,
        x="experiment_group",
        y="Delivered_Orders",
        color="experiment_group",
        title="Orders by Experiment Group"
    )

    st.plotly_chart(fig7, use_container_width=True)

    st.dataframe(
        experiment_summary.round(2),
        use_container_width=True,
        hide_index=True
    )

else:
    st.info("Select control and free_delivery to see experiment results.")


# ==================================================
# 14. WEEKLY EXPERIMENT LIFT
# ==================================================

st.subheader("📈 Weekly Free-Delivery Effect")

lift_file = PROCESSED_DIR / "weekly_experiment_lift.csv"

if lift_file.exists():

    weekly_lift = pd.read_csv(lift_file)

    fig8 = px.line(
        weekly_lift,
        x="experiment_week",
        y="lift_pct",
        markers=True,
        title="Weekly Free-Delivery Lift (%)"
    )

    st.plotly_chart(fig8, use_container_width=True)

    st.dataframe(
        weekly_lift.round(2),
        use_container_width=True,
        hide_index=True
    )

else:
    st.warning("Weekly experiment lift file not found.")


# ==================================================
# 15. DAILY TREND
# ==================================================

st.subheader("📅 Daily Delivered Orders")

daily = (
    filtered.groupby("date")
    .size()
    .reset_index(name="Orders")
)

fig9 = px.line(
    daily,
    x="date",
    y="Orders",
    markers=True,
    title="Daily Delivered Order Trend"
)

st.plotly_chart(fig9, use_container_width=True)


# ==================================================
# 16. AGGREGATED DOWNLOAD
# ==================================================

st.divider()
st.subheader("📥 Download Business Report")

detail = (
    filtered.groupby(
        ["date", "city_clean", "period", "experiment_group"]
    )
    .agg(
        Delivered_Orders=("order_id", "count"),
        Unique_Customers=("customer_id", "nunique"),
        Total_GMV=("gmv", "sum"),
        Average_GMV=("gmv", "mean"),
        Average_CM=("contribution_margin", "mean")
    )
    .reset_index()
    .sort_values("date", ascending=False)
)

st.dataframe(
    detail.round(2),
    use_container_width=True,
    hide_index=True
)

csv = detail.to_csv(index=False).encode("utf-8")

st.download_button(
    "Download Aggregated Report",
    data=csv,
    file_name="zippto_business_report.csv",
    mime="text/csv"
)


# ==================================================
# 17. FOOTER
# ==================================================

st.divider()

st.caption(
    "Zippto Night Owl Analytics | "
    "Data source: cleaned project dataset | "
    "All timestamps in IST."
)
