
from pathlib import Path
import json
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(
    page_title="Zippto Night Owl Analytics",
    page_icon="🌙",
    layout="wide"
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Dataset"

st.title("🌙 Zippto Night Owl Analytics")
st.caption("Late Night Delivery Business Intelligence Dashboard")

@st.cache_data
def load_data():
    orders = pd.read_csv(DATA / "orders.csv")
    customers = pd.read_csv(DATA / "customers.csv")
    stores = pd.read_csv(DATA / "stores.csv")
    experiment = pd.read_csv(DATA / "experiment_assignment.csv")
    rider_cost = pd.read_csv(DATA / "cost_rider_by_hour.csv")

    with open(DATA / "cost_sheet.json") as f:
        costs = json.load(f)

    return orders, customers, stores, experiment, rider_cost, costs

try:
    orders, customers, stores, experiment, rider_cost, costs = load_data()
except Exception as e:
    st.error(f"Dataset loading error: {e}")
    st.stop()

df = orders.copy()

# Data cleaning
raw_count = len(df)
duplicate_count = int(df.duplicated("order_id").sum())
df = df.drop_duplicates("order_id").copy()

df["city"] = df["city"].astype(str).str.strip().str.title()

# Parse timestamps: explicit Z = UTC; naive = IST
raw_time = df["created_at"].astype(str)
utc_rows = raw_time.str.endswith("Z", na=False).sum()

def convert_ist(value):
    timestamp = pd.to_datetime(value, errors="coerce")
    if pd.isna(timestamp):
        return pd.NaT
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("Asia/Kolkata")
    return timestamp.tz_convert("Asia/Kolkata")

df["created_at"] = raw_time.apply(convert_ist)
df = df.dropna(subset=["created_at"])

df["hour"] = df["created_at"].dt.hour
df["night"] = df["hour"].between(0, 3)
df["period"] = df["night"].map({True: "Night", False: "Day"})
df["week"] = df["created_at"].dt.strftime("%Y-W%U")

# Delivered, non-test orders
df["is_test"] = df["is_test"].astype(str).str.lower().isin(["true", "1", "yes"])
delivered = df[
    (df["status"].str.upper() == "DELIVERED") &
    (~df["is_test"])
].copy()

launch_date = pd.Timestamp("2026-09-28", tz="Asia/Kolkata")
delivered = delivered[
    delivered["created_at"] >= launch_date
].copy()

# Rider and packaging costs
rider_map = rider_cost.set_index("hour")["rider_cost_per_order"]
delivered["rider_cost"] = delivered["hour"].map(rider_map).fillna(0)
delivered["packaging_cost"] = costs["packaging_cost_per_order"]

# Revenue and margin
delivered["net_revenue"] = (
    (delivered["gmv"] - delivered["discount"])
    * costs["gross_margin_on_goods"]
    + delivered["delivery_fee"]
)

delivered["store_cost"] = 0.0

enabled_stores = stores[
    stores["night_enabled"].astype(str).str.lower()
    .isin(["true", "1"])
]["store_id"]

night_orders = delivered[
    delivered["night"] &
    delivered["store_id"].isin(enabled_stores)
]

for (store, date), group in night_orders.groupby(
    ["store_id", delivered.loc[night_orders.index, "created_at"].dt.date]
):
    allocated = (
        costs["night_store_cost_per_store_per_night_inr"]
        / len(group)
    )
    delivered.loc[group.index, "store_cost"] = allocated

delivered["contribution_margin"] = (
    delivered["net_revenue"]
    - delivered["rider_cost"]
    - delivered["packaging_cost"]
    - delivered["store_cost"]
)

delivered["on_time"] = (
    delivered["delivered_minutes"]
    <= delivered["promised_minutes"]
)

# Sidebar filters
st.sidebar.header("Dashboard Filters")

cities = sorted(delivered["city"].unique())
selected_cities = st.sidebar.multiselect(
    "Select City", cities, default=cities
)

periods = st.sidebar.multiselect(
    "Order Period",
    ["Night", "Day"],
    default=["Night", "Day"]
)

filtered = delivered[
    delivered["city"].isin(selected_cities) &
    delivered["period"].isin(periods)
].copy()

# KPI section
st.subheader("Executive Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Delivered Orders", f"{len(filtered):,}")
c2.metric("Total GMV", f"₹{filtered.gmv.sum():,.0f}")
c3.metric(
    "Average Order Value",
    f"₹{filtered.gmv.mean():,.2f}" if len(filtered) else "₹0"
)
c4.metric(
    "Contribution / Order",
    f"₹{filtered.contribution_margin.mean():,.2f}"
    if len(filtered) else "₹0"
)

# Night and Day analysis
st.divider()
st.subheader("Night vs Day Analysis")

summary = filtered.groupby("period").agg(
    Orders=("order_id", "count"),
    GMV=("gmv", "sum"),
    AOV=("gmv", "mean"),
    On_Time=("on_time", "mean"),
    Contribution=("contribution_margin", "mean")
).reset_index()

if not summary.empty:
    summary["On_Time"] *= 100
    st.dataframe(summary, use_container_width=True)

    st.plotly_chart(
        px.bar(summary, x="period", y="Orders",
               title="Night vs Day Orders"),
        use_container_width=True
    )

# City analysis
st.divider()
st.subheader("City-wise Performance")

city_data = filtered.groupby("city").agg(
    Orders=("order_id", "count"),
    GMV=("gmv", "sum"),
    Margin=("contribution_margin", "sum")
).reset_index()

st.plotly_chart(
    px.bar(city_data, x="city", y="GMV",
           title="GMV by City"),
    use_container_width=True
)

st.dataframe(city_data, use_container_width=True)

# Data quality
st.divider()
st.subheader("Data Quality Report")

quality = pd.DataFrame({
    "Metric": [
        "Raw order rows",
        "Duplicate order IDs removed",
        "UTC timestamp rows",
        "Cleaned delivered orders since launch"
    ],
    "Count": [
        raw_count,
        duplicate_count,
        utc_rows,
        len(delivered)
    ]
})

st.dataframe(quality, use_container_width=True)

# Customer analysis
st.divider()
st.subheader("Customer Analytics")

night_customer_orders = delivered[
    delivered["night"]
].groupby("customer_id").size()

repeat_rate = (
    night_customer_orders.ge(2).mean() * 100
    if len(night_customer_orders) else 0
)

st.metric("Night Repeat Rate", f"{repeat_rate:.2f}%")

# Experiment analysis
st.divider()
st.subheader("Free Delivery Experiment")

experiment_data = delivered.merge(
    experiment[["customer_id", "experiment_group"]],
    on="customer_id",
    how="inner"
)

exp_summary = experiment_data[
    experiment_data["night"]
].groupby("experiment_group").agg(
    Night_Orders=("order_id", "count"),
    Customers=("customer_id", "nunique"),
    GMV=("gmv", "sum")
).reset_index()

st.dataframe(exp_summary, use_container_width=True)

st.info(
    "Experiment significance, confidence intervals and "
    "randomisation checks require further statistical validation."
)

# Download
st.divider()
st.subheader("Download Analysis")

st.download_button(
    "Download Cleaned Delivered Orders",
    delivered.to_csv(index=False).encode("utf-8"),
    "zippto_cleaned_orders.csv",
    "text/csv"
)

st.success("Dashboard loaded successfully.")
