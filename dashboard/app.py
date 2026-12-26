
from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Zippto | Night Owl Analytics",
    page_icon="🌙",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Dataset"
DOCS = ROOT / "docs"
LAUNCH = pd.Timestamp("2026-09-28 00:00:00",
                      tz="Asia/Kolkata")

# =========================================================
# 2. PROFESSIONAL POWER BI STYLE
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

.stApp {
    background: #F3F6FB;
    color: #17243A;
    font-family: 'DM Sans', sans-serif;
}

.block-container {
    max-width: 1550px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: #101B33;
}

[data-testid="stSidebar"] * {
    color: #FFFFFF !important;
}

.hero {
    background: linear-gradient(115deg,#101B33,#1C3564,#315DCE);
    padding: 30px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
    box-shadow: 0 8px 25px #1a315322;
}

.hero h1 {
    color: white;
    font-size: 32px;
    font-weight: 800;
    margin: 0;
}

.hero p {
    color: #D5E2FA;
    font-size: 14px;
}

.kpi {
    background: white;
    border: 1px solid #E4EAF3;
    border-radius: 14px;
    padding: 18px;
    min-height: 120px;
    box-shadow: 0 4px 14px #1c30520a;
}

.kpi-label {
    font-size: 11px;
    font-weight: 800;
    color: #75839A;
    letter-spacing: .8px;
}

.kpi-value {
    font-size: 27px;
    font-weight: 800;
    color: #172A4A;
    margin-top: 10px;
}

.kpi-note {
    font-size: 11px;
    color: #8794A8;
    margin-top: 5px;
}

.section-title {
    font-size: 21px;
    font-weight: 800;
    color: #1A2B49;
    margin: 24px 0 12px;
}

div[data-testid="stDataFrame"] {
    border-radius: 10px;
}

.stTabs [aria-selected="true"] {
    color: #2856B6 !important;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# 3. HELPER FUNCTIONS
# =========================================================

def normalise_name(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def find_col(df, aliases, required=False):
    """Find a column even when spaces/capitalisation differ."""

    lookup = {
        normalise_name(c): c
        for c in df.columns
    }

    for alias in aliases:
        key = normalise_name(alias)
        if key in lookup:
            return lookup[key]

    if required:
        raise ValueError(
            "Required column not found. Tried: "
            + ", ".join(aliases)
            + ". Available columns: "
            + ", ".join(map(str, df.columns))
        )

    return None


def read_csv_safe(path):
    try:
        return pd.read_csv(path, low_memory=False)
    except Exception:
        return pd.read_csv(path, encoding="latin1",
                           low_memory=False)


def money(value):
    if pd.isna(value):
        value = 0
    return f"₹{value:,.2f}"


def metric(label, value, note):
    st.markdown(
        f"""
        <div class="kpi">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def get_cost(costs, possible_names, default=0):
    """Read cost values with flexible JSON key names."""

    if isinstance(costs, dict):
        for key in possible_names:
            if key in costs:
                try:
                    return float(costs[key])
                except (TypeError, ValueError):
                    pass

        for value in costs.values():
            if isinstance(value, dict):
                result = get_cost(value, possible_names, None)
                if result is not None:
                    return result

    return default


def parse_ist(value):
    """Aware timestamps convert to IST; naive timestamps are treated as IST."""

    try:
        x = pd.Timestamp(value)

        if pd.isna(x):
            return pd.NaT

        if x.tzinfo is None:
            return x.tz_localize("Asia/Kolkata")

        return x.tz_convert("Asia/Kolkata")

    except Exception:
        return pd.NaT


def read_markdown(filename):
    path = DOCS / filename

    if path.exists():
        return path.read_text(encoding="utf-8")

    return "Report file not found in the docs folder."


# =========================================================
# 4. LOAD DATASET
# =========================================================

@st.cache_data(show_spinner="Loading Zippto dataset...")

def load_data():

    candidates = [
        DATA / "orders.csv",
        DATA / "all data.csv",
        DATA / "all_data.csv",
        ROOT / "Dataset" / "orders.csv",
        ROOT / "data" / "raw" / "orders.csv"
    ]

    orders_path = next(
        (p for p in candidates if p.exists()),
        None
    )

    if orders_path is None:
        raise FileNotFoundError(
            "Cannot find orders.csv or all data.csv "
            "inside the Dataset folder."
        )

    orders = read_csv_safe(orders_path)

    def optional_csv(filename):
        path = DATA / filename
        if path.exists():
            return read_csv_safe(path)
        return pd.DataFrame()

    stores = optional_csv("stores.csv")
    customers = optional_csv("customers.csv")
    experiment = optional_csv("experiment_assignment.csv")
    rider = optional_csv("cost_rider_by_hour.csv")

    cost_path = DATA / "cost_sheet.json"

    costs = {}

    if cost_path.exists():
        with open(cost_path, encoding="utf-8") as f:
            costs = json.load(f)

    return orders, stores, customers, experiment, rider, costs


try:
    orders, stores, customers, experiment, rider_cost, costs = load_data()

except Exception as error:
    st.error("Dataset loading failed.")
    st.exception(error)
    st.stop()


# =========================================================
# 5. STANDARDISE COLUMN NAMES
# =========================================================

df = orders.copy()

df.columns = [
    str(c).strip().lower().replace(" ", "_")
    for c in df.columns
]

# Find important columns dynamically.

order_col = find_col(
    df,
    ["order_id", "orderid", "id", "order_number"]
)

customer_col = find_col(
    df,
    ["customer_id", "customerid", "user_id", "userid"]
)

store_col = find_col(
    df,
    ["store_id", "storeid"]
)

city_col = find_col(
    df,
    ["city", "city_name", "location"]
)

date_col = find_col(
    df,
    ["created_at", "order_time", "order_timestamp",
     "ordered_at", "timestamp", "order_date"],
    required=True
)

status_col = find_col(
    df,
    ["status", "order_status", "delivery_status"]
)

gmv_col = find_col(
    df,
    ["gmv", "order_gmv", "gross_merchandise_value",
     "order_value", "amount", "total_amount"],
    required=True
)

discount_col = find_col(
    df,
    ["discount", "discount_amount", "promo_discount"]
)

delivery_fee_col = find_col(
    df,
    ["delivery_fee", "delivery_charge"]
)

refund_col = find_col(
    df,
    ["refund", "refund_amount", "refunded_amount",
     "refund_gmv"]
)

promised_col = find_col(
    df,
    ["promised_minutes", "promised_delivery_minutes",
     "sla_minutes", "promised_time"]
)

delivered_col = find_col(
    df,
    ["delivered_minutes", "actual_delivery_minutes",
     "delivery_minutes", "actual_minutes"]
)

test_col = find_col(
    df,
    ["is_test", "test_order", "is_test_order"]
)

# =========================================================
# 6. DATA CLEANING
# =========================================================

raw_rows = len(df)

if order_col:
    duplicate_rows = int(df.duplicated(order_col).sum())
    df = df.drop_duplicates(order_col, keep="first").copy()
else:
    duplicate_rows = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()

# Standardise names.

if city_col:
    city_aliases = {
        "blr": "Bengaluru",
        "bangalore": "Bengaluru",
        "bengaluru": "Bengaluru",
        "bombay": "Mumbai",
        "mumbai": "Mumbai",
        "gurgaon": "Gurugram",
        "gurugram": "Gurugram",
        "ggn": "Gurugram",
        "hyd": "Hyderabad",
        "hyderabad": "Hyderabad"
    }

    df["city"] = (
        df[city_col]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(city_aliases)
        .fillna(df[city_col].astype(str).str.strip().str.title())
    )

else:
    df["city"] = "Unknown"

# Standardise IDs.

if order_col:
    df["order_id"] = df[order_col].astype(str)
else:
    df["order_id"] = [f"ROW_{i}" for i in range(len(df))]

if customer_col:
    df["customer_id"] = df[customer_col].astype(str)
else:
    df["customer_id"] = "Unknown"

if store_col:
    df["store_id"] = df[store_col].astype(str)
else:
    df["store_id"] = "Unknown"

# UTC timestamp count.

timestamp_text = df[date_col].astype(str)

utc_rows = int(
    timestamp_text.str.contains(
        r"Z$|\+00:00$",
        regex=True,
        na=False
    ).sum()
)

df["created_at"] = timestamp_text.map(parse_ist)

invalid_timestamps = int(df["created_at"].isna().sum())

df = df.dropna(subset=["created_at"]).copy()

# Numeric conversion.

df["gmv"] = pd.to_numeric(
    df[gmv_col], errors="coerce"
).fillna(0)

df["discount"] = (
    pd.to_numeric(df[discount_col], errors="coerce").fillna(0)
    if discount_col else 0
)

df["delivery_fee"] = (
    pd.to_numeric(df[delivery_fee_col], errors="coerce").fillna(0)
    if delivery_fee_col else 0
)

df["refund"] = (
    pd.to_numeric(df[refund_col], errors="coerce").fillna(0)
    if refund_col else 0
)

df["promised_minutes"] = (
    pd.to_numeric(df[promised_col], errors="coerce")
    if promised_col else np.nan
)

df["delivered_minutes"] = (
    pd.to_numeric(df[delivered_col], errors="coerce")
    if delivered_col else np.nan
)

# Test orders.

if test_col:
    test_values = (
        df[test_col].astype(str).str.lower().str.strip()
    )

    df["is_test"] = test_values.isin(
        ["true", "1", "yes", "y"]
    )
else:
    df["is_test"] = False

# Delivered orders.

if status_col:
    status = df[status_col].astype(str).str.upper().str.strip()

    df = df[
        status.isin(["DELIVERED", "COMPLETED", "SUCCESS"])
    ].copy()

df = df[~df["is_test"]].copy()

# =========================================================
# 7. NIGHT AND DAY CLASSIFICATION
# =========================================================

df["hour"] = df["created_at"].dt.hour

df["period"] = np.where(
    df["hour"].between(0, 3),
    "Night",
    "Day"
)

df["week_start"] = (
    df["created_at"]
    .dt.tz_localize(None)
    .dt.to_period("W")
    .dt.start_time
)

df["date"] = df["created_at"].dt.date

# Launch period.

df = df[df["created_at"] >= LAUNCH].copy()

if df.empty:
    st.error(
        "No delivered orders found after launch date. "
        "Check timestamp columns and launch date."
    )
    st.stop()

# =========================================================
# 8. COST CALCULATION
# =========================================================

packaging_cost = get_cost(
    costs,
    ["packaging_cost_per_order", "packaging_cost"],
    0
)

goods_margin = get_cost(
    costs,
    ["gross_margin_on_goods", "gross_margin", "product_margin"],
    1
)

night_store_cost = get_cost(
    costs,
    [
        "night_store_cost_per_store_per_night_inr",
        "night_store_cost_per_store_per_night",
        "night_store_cost"
    ],
    0
)

# Rider cost lookup.

df["rider_cost"] = 0.0

if not rider_cost.empty:

    hour_col = find_col(
        rider_cost,
        ["hour", "order_hour"]
    )

    cost_col = find_col(
        rider_cost,
        ["rider_cost_per_order", "rider_cost", "cost_per_order"]
    )

    if hour_col and cost_col:

        rider_map = dict(
            zip(
                pd.to_numeric(rider_cost[hour_col], errors="coerce"),
                pd.to_numeric(rider_cost[cost_col], errors="coerce")
            )
        )

        df["rider_cost"] = df["hour"].map(rider_map).fillna(0)

df["packaging_cost"] = packaging_cost

df["net_revenue"] = (
    (df["gmv"] - df["refund"].abs() - df["discount"])
    * goods_margin
    + df["delivery_fee"]
)

# Night store costs.

df["store_cost"] = 0.0

if not stores.empty and night_store_cost > 0:

    sid_col = find_col(stores, ["store_id", "storeid"])
    enabled_col = find_col(
        stores,
        ["night_enabled", "is_night_enabled"]
    )

    if sid_col and enabled_col:

        enabled = stores[
            stores[enabled_col].astype(str).str.lower().isin(
                ["true", "1", "yes"]
            )
        ][sid_col].astype(str).tolist()

        night_df = df[
            (df["period"] == "Night")
            & df["store_id"].isin(enabled)
        ].copy()

        # Allocate the store-night cost over its observed orders.
        store_night_counts = (
            night_df.groupby(["store_id", "date"])["order_id"]
            .transform("count")
        )

        df.loc[night_df.index, "store_cost"] = (
            night_store_cost / store_night_counts
        )

df["contribution"] = (
    df["net_revenue"]
    - df["rider_cost"]
    - df["packaging_cost"]
    - df["store_cost"]
)

df["on_time"] = (
    df["promised_minutes"].notna()
    & df["delivered_minutes"].notna()
    & (df["delivered_minutes"] <= df["promised_minutes"])
)

df["refunded_gmv"] = df["refund"].abs()

# =========================================================
# 9. SIDEBAR FILTERS
# =========================================================

st.sidebar.markdown("## 🌙 ZIPPT0 ANALYTICS")
st.sidebar.caption("EXECUTIVE BUSINESS INTELLIGENCE")
st.sidebar.markdown("---")

min_date = df["created_at"].min().date()
max_date = df["created_at"].max().date()

date_range = st.sidebar.date_input(
    "Select date range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date = min_date
    end_date = max_date

cities = sorted(df["city"].dropna().unique())

selected_cities = st.sidebar.multiselect(
    "Select City",
    cities,
    default=cities
)

selected_periods = st.sidebar.multiselect(
    "Order Period",
    ["Night", "Day"],
    default=["Night", "Day"]
)

# Experiment group filter.

exp_customer = None
exp_group_col = None

if not experiment.empty:

    exp_customer = find_col(
        experiment,
        ["customer_id", "user_id"]
    )

    exp_group_col = find_col(
        experiment,
        ["experiment_group", "group", "treatment_group"]
    )

    if exp_customer and exp_group_col:
        groups = sorted(
            experiment[exp_group_col].dropna().astype(str).unique()
        )

        selected_groups = st.sidebar.multiselect(
            "Experiment Group",
            groups,
            default=groups
        )
    else:
        selected_groups = []

else:
    selected_groups = []

base = df[
    df["created_at"].dt.date.between(start_date, end_date)
    & df["city"].isin(selected_cities)
    & df["period"].isin(selected_periods)
].copy()

if selected_groups and exp_customer and exp_group_col:

    exp_map = experiment[
        [exp_customer, exp_group_col]
    ].drop_duplicates()

    exp_map.columns = ["customer_id", "experiment_group"]

    base = base.merge(
        exp_map,
        on="customer_id",
        how="left"
    )

    base = base[
        base["experiment_group"].astype(str).isin(selected_groups)
    ]

# =========================================================
# 10. DASHBOARD HEADER
# =========================================================

st.markdown("""
<div class="hero">
    <h1>🌙 Zippto Night Owl Analytics</h1>
    <p>Late Night Delivery | Profitability | Customer Behaviour |
    Experiment Intelligence</p>
    <p>Executive Business Intelligence Dashboard · India · 2026</p>
</div>
""", unsafe_allow_html=True)

if base.empty:
    st.warning("No records match the selected filters.")
    st.stop()

# =========================================================
# 11. EXECUTIVE KPI CARDS
# =========================================================

total_orders = len(base)
total_gmv = base["gmv"].sum()
aov = base["gmv"].mean()
night_orders = int((base["period"] == "Night").sum())
night_share = night_orders / total_orders * 100
avg_margin = base["contribution"].mean()
ontime_pct = base["on_time"].mean() * 100

st.markdown(
    '<div class="section-title">📊 Executive Overview</div>',
    unsafe_allow_html=True
)

k = st.columns(5)

with k[0]:
    metric("DELIVERED ORDERS", f"{total_orders:,}", "Clean delivered orders")

with k[1]:
    metric("TOTAL GMV", money(total_gmv), "Gross merchandise value")

with k[2]:
    metric("AVERAGE ORDER VALUE", money(aov), "Average GMV per order")

with k[3]:
    metric("NIGHT ORDER SHARE", f"{night_share:.2f}%", "00:00 to 04:00 IST")

with k[4]:
    metric("CONTRIBUTION / ORDER", money(avg_margin), "Average contribution")

st.markdown("---")

# =========================================================
# 12. DASHBOARD TABS
# =========================================================

tabs = st.tabs([
    "📊 Overview",
    "💰 Profitability",
    "🗺️ City Map",
    "👥 Customers",
    "🧪 Experiment",
    "🧹 Data Quality",
    "📋 CFO & AI Reports",
    "🔎 Data Explorer"
])

# =========================================================
# TAB 1: OVERVIEW
# =========================================================

with tabs[0]:

    st.markdown("### Night vs Day Analysis")

    summary = base.groupby("period").agg(
        Orders=("order_id", "count"),
        GMV=("gmv", "sum"),
        AOV=("gmv", "mean"),
        Contribution=("contribution", "mean"),
        On_Time=("on_time", "mean"),
        Refund_GMV=("refunded_gmv", "sum")
    ).reset_index()

    summary["On_Time"] *= 100

    summary["Refund_Rate"] = (
        summary["Refund_GMV"]
        / summary["GMV"].replace(0, np.nan)
        * 100
    )

    st.dataframe(
        summary.round(2),
        width="stretch",
        hide_index=True
    )

    left, right = st.columns(2)

    with left:

        st.markdown("#### Weekly order trend")

        weekly = (
            base.groupby(["week_start", "period"])
            .size()
            .reset_index(name="Orders")
        )

        fig = px.line(
            weekly,
            x="week_start",
            y="Orders",
            color="period",
            markers=True,
            color_discrete_map={
                "Night": "#F39B43",
                "Day": "#315DCE"
            }
        )

        fig.update_layout(
            height=340,
            template="plotly_white",
            margin=dict(l=10, r=10, t=20, b=10)
        )

        st.plotly_chart(fig, width="stretch")

    with right:

        st.markdown("#### Night vs Day order mix")

        mix = base.groupby("period").size().reset_index(name="Orders")

        fig = px.pie(
            mix,
            names="period",
            values="Orders",
            hole=0.62,
            color="period",
            color_discrete_map={
                "Night": "#F39B43",
                "Day": "#315DCE"
            }
        )

        fig.update_layout(
            height=340,
            template="plotly_white"
        )

        st.plotly_chart(fig, width="stretch")

    st.markdown("#### City Performance")

    city = base.groupby("city").agg(
        Orders=("order_id", "count"),
        GMV=("gmv", "sum"),
        AOV=("gmv", "mean"),
        Contribution_per_order=("contribution", "mean"),
        On_time=("on_time", "mean")
    ).reset_index()

    city["On_time"] *= 100

    city = city.sort_values("GMV", ascending=False)

    left, right = st.columns([1.3, 1])

    with left:

        fig = px.bar(
            city,
            x="city",
            y="GMV",
            color="GMV",
            text_auto=".2s",
            color_continuous_scale=["#B8C9F2", "#244EA5"]
        )

        fig.update_layout(
            height=330,
            template="plotly_white",
            coloraxis_showscale=False
        )

        st.plotly_chart(fig, width="stretch")

    with right:

        st.dataframe(
            city.round(2),
            width="stretch",
            hide_index=True
        )

# =========================================================
# TAB 2: PROFITABILITY
# =========================================================

with tabs[1]:

    st.markdown("### 💰 Contribution Margin Analysis")

    econ = base.groupby("period").agg(
        Orders=("order_id", "count"),
        GMV=("gmv", "sum"),
        Discount=("discount", "sum"),
        Refund=("refunded_gmv", "sum"),
        Net_Revenue=("net_revenue", "sum"),
        Rider_Cost=("rider_cost", "sum"),
        Packaging_Cost=("packaging_cost", "sum"),
        Store_Cost=("store_cost", "sum"),
        Total_Contribution=("contribution", "sum"),
        Contribution_per_Order=("contribution", "mean")
    ).reset_index()

    st.dataframe(
        econ.round(2),
        width="stretch",
        hide_index=True
    )

    fig = px.bar(
        econ,
        x="period",
        y="Contribution_per_Order",
        color="period",
        text_auto=".2f",
        color_discrete_map={
            "Night": "#F39B43",
            "Day": "#315DCE"
        }
    )

    fig.add_hline(
        y=0,
        line_dash="dash",
        line_color="red"
    )

    fig.update_layout(
        height=350,
        template="plotly_white",
        showlegend=False
    )

    st.plotly_chart(fig, width="stretch")

    st.markdown("### Hourly Contribution")

    hourly = base.groupby("hour").agg(
        Orders=("order_id", "count"),
        Contribution=("contribution", "mean")
    ).reset_index()

    fig = px.bar(
        hourly,
        x="hour",
        y="Contribution",
        color="Contribution",
        color_continuous_scale=[
            "#D95B5B",
            "#F2B35D",
            "#2D9D78"
        ]
    )

    fig.add_hline(y=0, line_dash="dash", line_color="red")

    fig.update_layout(
        height=350,
        template="plotly_white",
        coloraxis_showscale=False
    )

    st.plotly_chart(fig, width="stretch")

    st.markdown("### City-wise Night Profitability")

    night_city = (
        base[base["period"] == "Night"]
        .groupby("city")
        .agg(
            Orders=("order_id", "count"),
            GMV=("gmv", "sum"),
            Contribution=("contribution", "mean")
        )
        .reset_index()
        .sort_values("Contribution")
    )

    st.dataframe(
        night_city.round(2),
        width="stretch",
        hide_index=True
    )

    st.caption(
        "Store-night cost is allocated over observed orders at enabled "
        "stores. Zero-order store-nights require operating schedule data "
        "to be included in a fully loaded cost model."
    )

# =========================================================
# TAB 3: GEOGRAPHIC MAP
# =========================================================

with tabs[2]:

    st.markdown("### 🗺️ City-wise Delivery Performance Map")

    coords = pd.DataFrame([
        {"city": "Bengaluru", "lat": 12.9716, "lon": 77.5946},
        {"city": "Mumbai", "lat": 19.0760, "lon": 72.8777},
        {"city": "Gurugram", "lat": 28.4595, "lon": 77.0266},
        {"city": "Hyderabad", "lat": 17.3850, "lon": 78.4867}
    ])

    map_data = city.merge(coords, on="city", how="inner")

    if not map_data.empty:

        map_data["GMV_label"] = map_data["GMV"].map(
            lambda x: f"₹{x:,.0f}"
        )

        # scatter_geo avoids the deprecated mapbox API.

        fig_map = px.scatter_geo(
            map_data,
            lat="lat",
            lon="lon",
            size="Orders",
            color="Contribution_per_order",
            hover_name="city",
            hover_data={
                "Orders": True,
                "GMV_label": True,
                "AOV": ":.2f",
                "Contribution_per_order": ":.2f",
                "On_time": ":.1f",
                "lat": False,
                "lon": False
            },
            color_continuous_scale=[
                "#D95B5B",
                "#F2B35D",
                "#2D9D78"
            ],
            size_max=35,
            projection="natural earth"
        )

        fig_map.update_geos(
            scope="asia",
            center={"lat": 20.2, "lon": 78.5},
            projection_scale=4.2,
            showcountries=True,
            showland=True,
            landcolor="#F0F3F8",
            showocean=True,
            oceancolor="#E7EFF9"
        )

        fig_map.update_layout(
            height=520,
            margin=dict(l=0, r=0, t=20, b=0),
            paper_bgcolor="white",
            coloraxis_colorbar_title="₹ / order"
        )

        st.plotly_chart(
            fig_map,
            width="stretch"
        )

        st.caption(
            "Markers show approximate city-centre locations, "
            "not individual stores or customer addresses."
        )

    else:
        st.warning("No city coordinates available for selected data.")

    st.markdown("### City comparison")

    st.dataframe(
        city.round(2),
        width="stretch",
        hide_index=True
    )

# =========================================================
# TAB 4: CUSTOMER ANALYSIS
# =========================================================

with tabs[3]:

    st.markdown("### 👥 Customer Behaviour")

    night_customers = (
        base[base["period"] == "Night"]
        .groupby("customer_id")
        .size()
    )

    night_repeat_rate = (
        night_customers.ge(2).mean() * 100
        if len(night_customers) else 0
    )

    repeat_customers = int(night_customers.ge(2).sum())

    c1, c2, c3 = st.columns(3)

    with c1:
        metric(
            "NIGHT CUSTOMERS",
            f"{len(night_customers):,}",
            "Unique customers"
        )

    with c2:
        metric(
            "REPEAT CUSTOMERS",
            f"{repeat_customers:,}",
            "2 or more night orders"
        )

    with c3:
        metric(
            "NIGHT REPEAT RATE",
            f"{night_repeat_rate:.2f}%",
            "Customers with 2+ night orders"
        )

    st.markdown("#### Customer order frequency")

    frequency = (
        base.groupby(["customer_id", "period"])
        .size()
        .reset_index(name="Orders")
    )

    fig = px.histogram(
        frequency,
        x="Orders",
        color="period",
        barmode="overlay",
        color_discrete_map={
            "Night": "#F39B43",
            "Day": "#315DCE"
        }
    )

    fig.update_layout(
        height=350,
        template="plotly_white"
    )

    st.plotly_chart(fig, width="stretch")

    st.markdown("#### Customer order details")

    customer_summary = (
        base.groupby("customer_id")
        .agg(
            Total_Orders=("order_id", "count"),
            Total_GMV=("gmv", "sum"),
            Total_Contribution=("contribution", "sum")
        )
        .reset_index()
        .sort_values("Total_Orders", ascending=False)
    )

    st.dataframe(
        customer_summary.head(100),
        width="stretch",
        hide_index=True
    )

# =========================================================
# TAB 5: EXPERIMENT ANALYSIS
# =========================================================

with tabs[4]:

    st.markdown("### 🧪 Free Delivery Experiment")

    if (
        not experiment.empty
        and exp_customer
        and exp_group_col
    ):

        assigned = experiment[
            [exp_customer, exp_group_col]
        ].drop_duplicates()

        assigned.columns = [
            "customer_id",
            "experiment_group"
        ]

        # Count only orders in the selected launch period.
        experiment_orders = df.copy()

        exp_orders = experiment_orders.merge(
            assigned,
            on="customer_id",
            how="inner"
        )

        # Assignment users must remain in the denominator,
        # including users who did not order.
        night_counts = (
            exp_orders[exp_orders["period"] == "Night"]
            .groupby("customer_id")
            .size()
            .rename("night_orders")
        )

        all_counts = (
            exp_orders.groupby("customer_id")
            .size()
            .rename("all_orders")
        )

        user_exp = assigned.copy()

        user_exp = user_exp.merge(
            night_counts,
            left_on="customer_id",
            right_index=True,
            how="left"
        )

        user_exp = user_exp.merge(
            all_counts,
            left_on="customer_id",
            right_index=True,
            how="left"
        )

        user_exp[["night_orders", "all_orders"]] = (
            user_exp[["night_orders", "all_orders"]]
            .fillna(0)
        )

        experiment_summary = (
            user_exp.groupby("experiment_group")
            .agg(
                Assigned_Users=("customer_id", "nunique"),
                Night_Orders=("night_orders", "sum"),
                All_Orders=("all_orders", "sum"),
                Night_Orders_Per_User=("night_orders", "mean"),
                Orders_Per_User=("all_orders", "mean")
            )
            .reset_index()
        )

        st.dataframe(
            experiment_summary.round(4),
            width="stretch",
            hide_index=True
        )

        if len(experiment_summary) == 2:

            vals = experiment_summary[
                "Night_Orders_Per_User"
            ].tolist()

            control = vals[0]
            treatment = vals[1]

            lift = (
                (treatment - control) / control * 100
                if control else np.nan
            )

            a, b, c = st.columns(3)

            with a:
                metric(
                    "CONTROL",
                    f"{control:.4f}",
                    "Night orders per assigned user"
                )

            with b:
                metric(
                    "FREE DELIVERY",
                    f"{treatment:.4f}",
                    "Night orders per assigned user"
                )

            with c:
                metric(
                    "RELATIVE LIFT",
                    f"{lift:.2f}%" if pd.notna(lift) else "N/A",
                    "Treatment vs control"
                )

            st.info(
                "This is a descriptive experiment readout. "
                "A causal conclusion also requires randomisation "
                "balance, confidence intervals, significance tests, "
                "AOV and contribution analysis."
            )

        st.markdown("#### Experiment weekly trend")

        exp_orders["week_start"] = (
            exp_orders["created_at"]
            .dt.tz_localize(None)
            .dt.to_period("W")
            .dt.start_time
        )

        exp_week = (
            exp_orders.groupby(
                ["week_start", "experiment_group"]
            )
            .size()
            .reset_index(name="Orders")
        )

        fig = px.line(
            exp_week,
            x="week_start",
            y="Orders",
            color="experiment_group",
            markers=True
        )

        fig.update_layout(
            height=350,
            template="plotly_white"
        )

        st.plotly_chart(fig, width="stretch")

    else:
        st.warning(
            "Experiment assignment file or its customer/group "
            "columns are missing."
        )

# =========================================================
# TAB 6: DATA QUALITY
# =========================================================

with tabs[5]:

    st.markdown("### 🧹 Data Quality Report")

    quality = pd.DataFrame({
        "Data Quality Check": [
            "Raw rows",
            "Duplicate rows removed",
            "UTC timestamp rows detected",
            "Invalid timestamps removed",
            "Cleaned delivered orders since launch",
            "Test orders excluded"
        ],
        "Count": [
            raw_rows,
            duplicate_rows,
            utc_rows,
            invalid_timestamps,
            len(df),
            int(orders.shape[0] - len(df) - duplicate_rows
                - invalid_timestamps)
        ]
    })

    st.dataframe(
        quality,
        width="stretch",
        hide_index=True
    )

    st.markdown("#### Column validation")

    validation = pd.DataFrame({
        "Column": [
            "Order ID",
            "Customer ID",
            "City",
            "Timestamp",
            "GMV",
            "Discount",
            "Delivery fee",
            "Refund"
        ],
        "Detected": [
            bool(order_col),
            bool(customer_col),
            bool(city_col),
            bool(date_col),
            bool(gmv_col),
            bool(discount_col),
            bool(delivery_fee_col),
            bool(refund_col)
        ]
    })

    st.dataframe(
        validation,
        width="stretch",
        hide_index=True
    )

    st.markdown("#### City standardisation")

    st.dataframe(
        df["city"].value_counts().rename_axis("City")
        .reset_index(name="Orders"),
        width="stretch",
        hide_index=True
    )

    st.markdown("#### Analysis definitions")

    st.write("""
    - Night: 00:00–03:59 IST.
    - Day: All other hours.
    - Launch date: 28 September 2026.
    - On-time: Delivered minutes less than or equal to promised minutes.
    - Repeat customer: At least two night orders in the selected period.
    - Contribution: Net revenue minus rider, packaging and allocated store costs.
    """)

# =========================================================
# TAB 7: CFO AND AI REPORTS
# =========================================================

with tabs[6]:

    st.markdown("### 📋 CFO Decision Memo")

    cfo = read_markdown("CFO_memo.md")

    st.markdown(cfo)

    st.markdown("---")

    st.markdown("### 🤖 AI Judgment")

    ai = read_markdown("AI_judgment.md")

    st.markdown(ai)

    st.markdown("---")

    st.markdown("### 📄 Full Project Report")

    report = read_markdown("README_report.md")

    st.markdown(report)

# =========================================================
# TAB 8: DATA EXPLORER
# =========================================================

with tabs[7]:

    st.markdown("### 🔎 Explore Filtered Orders")

    st.write(
        f"Showing {len(base):,} orders based on your selected filters."
    )

    st.dataframe(
        base,
        width="stretch",
        hide_index=True
    )

    st.download_button(
        label="⬇ Download Filtered CSV",
        data=base.to_csv(index=False).encode("utf-8"),
        file_name="zippto_filtered_orders.csv",
        mime="text/csv"
    )

# =========================================================
# 13. FOOTER
# =========================================================

st.markdown("---")

st.markdown("""
<div style="text-align:center;color:#7A879A;padding:15px">
    <b>ZIPPT0 NIGHT OWL ANALYTICS</b><br>
    Built with Python · Pandas · Plotly · Streamlit<br>
    Business Intelligence | Data Analytics | AI-assisted Analysis
</div>
""", unsafe_allow_html=True)
