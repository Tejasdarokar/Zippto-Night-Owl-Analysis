
from pathlib import Path
import re
import json
import csv
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ==========================================================
# ZIPPTO NIGHT OWL ANALYTICS
# Professional Power BI Style Dashboard
# ==========================================================

st.set_page_config(
    page_title="Zippto | Night Owl Analytics",
    page_icon="🌙",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIRS = [
    ROOT / "Dataset",
    ROOT / "dataset",
    ROOT / "data",
    ROOT
]

LAUNCH_DATE = pd.Timestamp("2026-09-28")
NIGHT_START = 0
NIGHT_END = 4

# ==========================================================
# DESIGN
# ==========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: Inter, sans-serif;
}

.stApp {
    background: #F3F6FC;
}

.block-container {
    max-width: 1500px;
    padding-top: 1.5rem;
}

[data-testid="stSidebar"] {
    background: #14213D;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

[data-testid="stMetric"] {
    background: white;
    padding: 17px;
    border-radius: 12px;
    border: 1px solid #E5EAF2;
    box-shadow: 0 2px 8px rgba(20,40,80,.04);
}

[data-testid="stMetricLabel"] {
    color: #64748B;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: #14213D;
    font-weight: 800;
}

.hero {
    background: linear-gradient(120deg,#102447,#2457A6);
    padding: 28px;
    border-radius: 17px;
    color: white;
    margin-bottom: 20px;
}

.hero h1 {
    color: white;
    font-size: 32px;
    margin: 0;
}

.hero p {
    color: #DCE8FF;
    margin-top: 8px;
}

.section {
    color: #17345E;
    font-weight: 750;
    font-size: 23px;
    margin-top: 20px;
}

.small-note {
    color: #64748B;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# GENERAL HELPERS
# ==========================================================

def normalize_name(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def find_file(names):
    files = []

    for folder in DATA_DIRS:
        if folder.exists():
            files.extend(folder.rglob("*"))

    files = [p for p in files if p.is_file()]

    for name in names:
        for path in files:
            if path.name.lower() == name.lower():
                return path

    return None


def detect_delimiter(header):
    counts = {
        ",": 0,
        ";": 0,
        "\t": 0,
        "|": 0
    }

    inside_quotes = False
    i = 0

    while i < len(header):
        char = header[i]

        if char == '"':
            if inside_quotes and i + 1 < len(header) and header[i+1] == '"':
                i += 1
            else:
                inside_quotes = not inside_quotes

        elif not inside_quotes and char in counts:
            counts[char] += 1

        i += 1

    delimiter = max(counts, key=counts.get)

    if counts[delimiter] == 0:
        return ","

    return delimiter


@st.cache_data(show_spinner=False)
def load_csv(path):

    errors = []

    for encoding in ["utf-8-sig", "utf-8", "latin1"]:

        try:

            with open(path, "r", encoding=encoding, newline="") as f:
                header = next(
                    (line for line in f if line.strip()),
                    ""
                )

            if not header:
                return pd.DataFrame()

            delimiter = detect_delimiter(header)

            df = pd.read_csv(
                path,
                sep=delimiter,
                encoding=encoding,
                engine="python",
                quotechar='"',
                skipinitialspace=True,
                on_bad_lines="warn"
            )

            df.columns = [
                str(c).replace("\ufeff", "").strip().strip('"').strip("'")
                for c in df.columns
            ]

            # Retry semicolon parsing if the complete header
            # has accidentally been read as one column.
            if len(df.columns) == 1 and ";" in str(df.columns[0]):

                df = pd.read_csv(
                    path,
                    sep=";",
                    encoding=encoding,
                    engine="python",
                    quotechar='"',
                    skipinitialspace=True,
                    on_bad_lines="warn"
                )

                df.columns = [
                    str(c).replace("\ufeff", "").strip().strip('"').strip("'")
                    for c in df.columns
                ]

            if len(df.columns) <= 1:
                raise ValueError("CSV delimiter detection failed.")

            return df

        except Exception as exc:
            errors.append(str(exc))

    raise ValueError(
        "CSV reading failed: " + " | ".join(errors)
    )


def find_col(df, aliases, required=False):

    lookup = {
        normalize_name(c): c
        for c in df.columns
    }

    for alias in aliases:
        key = normalize_name(alias)

        if key in lookup:
            return lookup[key]

    if required:
        raise ValueError(
            "Required column missing: "
            + ", ".join(aliases)
            + ". Available columns: "
            + ", ".join(map(str, df.columns))
        )

    return None


def parse_dates(series):

    result = []

    for value in series:

        if pd.isna(value) or str(value).strip() == "":
            result.append(pd.NaT)
            continue

        try:
            timestamp = pd.Timestamp(str(value).strip())

            if timestamp.tzinfo is None:
                timestamp = timestamp.tz_localize(
                    "Asia/Kolkata",
                    ambiguous="NaT",
                    nonexistent="shift_forward"
                )
            else:
                timestamp = timestamp.tz_convert("Asia/Kolkata")

            result.append(timestamp)

        except Exception:
            result.append(pd.NaT)

    return pd.Series(
        pd.to_datetime(result, utc=True),
        index=series.index
    ).dt.tz_convert("Asia/Kolkata")


def number(series):
    return pd.to_numeric(
        series,
        errors="coerce"
    ).fillna(0)


def rupees(value):
    if pd.isna(value):
        return "—"
    return f"₹{value:,.2f}"


def percentage(value):
    if pd.isna(value):
        return "—"
    return f"{value:.2f}%"


def city_clean(series):

    mapping = {
        "blr": "Bengaluru",
        "bangalore": "Bengaluru",
        "bengaluru": "Bengaluru",
        "gurgaon": "Gurugram",
        "gurugram": "Gurugram",
        "bombay": "Mumbai",
        "mumbai": "Mumbai",
        "hydrabad": "Hyderabad",
        "hyderabad": "Hyderabad"
    }

    values = series.astype("string").str.strip()

    return (
        values.str.lower()
        .map(mapping)
        .fillna(values.str.title())
        .fillna("Unknown")
    )


def get_cost_value(obj, keywords):

    if isinstance(obj, dict):

        for key, value in obj.items():

            key_clean = normalize_name(key)

            if any(word in key_clean for word in keywords):
                if isinstance(value, (int, float)):
                    return float(value)

            found = get_cost_value(value, keywords)

            if found is not None:
                return found

    if isinstance(obj, list):

        for value in obj:

            found = get_cost_value(value, keywords)

            if found is not None:
                return found

    return None


# ==========================================================
# LOAD DATA
# ==========================================================

orders_path = find_file([
    "orders.csv",
    "all data.csv"
])

if orders_path is None:

    st.title("🌙 Zippto Night Owl Analytics")

    st.error(
        "Orders file not found. Upload orders.csv "
        "or all data.csv into the Dataset folder."
    )

    st.code("""
Zippto-Night-Owl-Analysis/
│
├── dashboard/
│   └── app.py
│
├── Dataset/
│   ├── orders.csv
│   ├── customers.csv
│   ├── stores.csv
│   ├── riders.csv
│   ├── experiment_assignment.csv
│   ├── cost_rider_by_hour.csv
│   └── cost_sheet.json
│
└── requirements.txt
""")

    st.stop()


try:
    raw = load_csv(str(orders_path))
except Exception as exc:
    st.error(f"CSV loading error: {exc}")
    st.stop()


if raw.empty:
    st.error("Orders file is empty.")
    st.stop()


# ==========================================================
# COLUMN DETECTION
# ==========================================================

try:

    order_col = find_col(
        raw,
        ["order_id", "orderid", "order_number", "id"],
        True
    )

    customer_col = find_col(
        raw,
        ["customer_id", "customerid", "user_id"],
        True
    )

    city_col = find_col(
        raw,
        ["city", "city_name", "delivery_city"]
    )

    date_col = find_col(
        raw,
        [
            "created_at",
            "order_time",
            "order_timestamp",
            "ordered_at",
            "timestamp",
            "order_date",
            "order_datetime",
            "created_on",
            "order_created_at",
            "order_placed_at",
            "placed_at",
            "created_at_ist",
            "created_at_utc"
        ],
        True
    )

    status_col = find_col(
        raw,
        ["status", "order_status", "delivery_status"]
    )

    gmv_col = find_col(
        raw,
        [
            "gmv",
            "order_value",
            "gross_merchandise_value",
            "subtotal",
            "order_amount",
            "amount"
        ],
        True
    )

    discount_col = find_col(
        raw,
        ["discount", "discount_amount", "promo_discount"]
    )

    refund_col = find_col(
        raw,
        ["refund", "refund_amount", "refunded_amount"]
    )

    promised_col = find_col(
        raw,
        ["promised_minutes", "promised_delivery_minutes"]
    )

    delivered_min_col = find_col(
        raw,
        [
            "delivered_minutes",
            "delivery_minutes",
            "actual_delivery_minutes"
        ]
    )

    delivered_at_col = find_col(
        raw,
        ["delivered_at", "delivery_timestamp"]
    )

    test_col = find_col(
        raw,
        ["is_test", "test_order", "is_dummy"]
    )

except ValueError as exc:

    st.error(str(exc))
    st.write("Detected columns:", list(raw.columns))
    st.stop()


# ==========================================================
# CLEAN DATA
# ==========================================================

df = raw.copy()

raw_rows = len(df)

duplicate_count = int(
    df.duplicated(subset=[order_col]).sum()
)

df = df.drop_duplicates(
    subset=[order_col],
    keep="first"
).copy()

df["_date"] = parse_dates(df[date_col])

invalid_dates = int(df["_date"].isna().sum())

df = df.dropna(subset=["_date"]).copy()

df["_hour"] = df["_date"].dt.hour

df["_period"] = np.where(
    df["_hour"].between(0, 3),
    "Night",
    "Day"
)

df["_week"] = df["_date"].dt.strftime("%G-W%V")

df["_week_start"] = (
    df["_date"].dt.strftime("%Y-%m-%d")
)

df["_since_launch"] = (
    df["_date"].dt.date >= LAUNCH_DATE.date()
)

df["_gmv"] = number(df[gmv_col])

df["_discount"] = (
    number(df[discount_col])
    if discount_col else 0.0
)

df["_refund"] = (
    number(df[refund_col])
    if refund_col else 0.0
)

negative_rows = int((df["_gmv"] < 0).sum())

df.loc[
    df["_gmv"] < 0,
    "_refund"
] += df.loc[
    df["_gmv"] < 0,
    "_gmv"
].abs()

if city_col:
    df["_city"] = city_clean(df[city_col])
else:
    df["_city"] = "Unknown"

if test_col:

    test_mask = (
        df[test_col]
        .astype(str)
        .str.lower()
        .isin(["1", "true", "yes", "y", "test"])
    )

else:
    test_mask = pd.Series(False, index=df.index)

if status_col:

    delivered_mask = (
        df[status_col]
        .astype(str)
        .str.lower()
        .str.contains("deliver", na=False)
    )

elif delivered_at_col:

    delivered_mask = df[delivered_at_col].notna()

else:

    delivered_mask = pd.Series(True, index=df.index)

    st.warning(
        "No delivery-status field detected. "
        "All non-test, non-negative-GMV records are "
        "being treated as delivered. Verify this assumption."
    )


base = df[
    delivered_mask
    & ~test_mask
    & (df["_gmv"] >= 0)
].copy()

base["_net_gmv"] = (
    base["_gmv"] - base["_refund"]
)

base["_net_revenue"] = (
    base["_gmv"]
    - base["_discount"]
    - base["_refund"]
)

if promised_col and delivered_min_col:

    promised = number(base[promised_col])

    actual = number(base[delivered_min_col])

    base["_on_time"] = (
        actual <= promised
    ).astype(float)

    base.loc[
        base[promised_col].isna()
        | base[delivered_min_col].isna(),
        "_on_time"
    ] = np.nan

elif promised_col and delivered_at_col:

    delivered_dates = parse_dates(
        base[delivered_at_col]
    )

    actual = (
        delivered_dates - base["_date"]
    ).dt.total_seconds() / 60

    promised = number(base[promised_col])

    base["_on_time"] = (
        actual <= promised
    ).astype(float)

    base.loc[
        actual.isna()
        | base[promised_col].isna(),
        "_on_time"
    ] = np.nan

else:
    base["_on_time"] = np.nan


since = base[
    base["_since_launch"]
].copy()


# ==========================================================
# COST DATA
# ==========================================================

rider_path = find_file([
    "cost_rider_by_hour.csv"
])

cost_path = find_file([
    "cost_sheet.json"
])

experiment_path = find_file([
    "experiment_assignment.csv"
])

rider_cost = None
cost_json = {}

if rider_path:

    try:
        rider_cost = load_csv(str(rider_path))
    except Exception:
        rider_cost = None

if cost_path:

    try:
        with open(cost_path, "r", encoding="utf-8") as f:
            cost_json = json.load(f)
    except Exception:
        cost_json = {}

packaging_cost = get_cost_value(
    cost_json,
    ["packagingcost", "packagingperorder"]
)

store_night_cost = get_cost_value(
    cost_json,
    ["nightstorecost", "storenightcost", "nightfixedcost"]
)

# Rider cost mapping
rider_hour_cost = {}

if rider_cost is not None and not rider_cost.empty:

    hour_col = find_col(
        rider_cost,
        ["hour", "order_hour", "time"]
    )

    cost_col = find_col(
        rider_cost,
        [
            "cost_per_order",
            "rider_cost",
            "cost",
            "rider_cost_per_order"
        ]
    )

    if hour_col and cost_col:

        rider_cost[hour_col] = pd.to_numeric(
            rider_cost[hour_col],
            errors="coerce"
        )

        rider_cost[cost_col] = pd.to_numeric(
            rider_cost[cost_col],
            errors="coerce"
        )

        rider_hour_cost = dict(
            zip(
                rider_cost[hour_col],
                rider_cost[cost_col]
            )
        )


# ==========================================================
# CONTRIBUTION MARGIN
# ==========================================================

since["_rider_cost"] = since["_hour"].map(
    rider_hour_cost
)

since["_packaging_cost"] = (
    packaging_cost
    if packaging_cost is not None
    else np.nan
)

since["_store_cost"] = np.where(
    since["_period"] == "Night",
    store_night_cost
    if store_night_cost is not None
    else np.nan,
    0
)

cost_available = (
    bool(rider_hour_cost)
    and packaging_cost is not None
    and store_night_cost is not None
)

if cost_available:

    since["_contribution"] = (
        since["_net_revenue"]
        - since["_rider_cost"]
        - since["_packaging_cost"]
        - since["_store_cost"]
    )

else:

    since["_contribution"] = np.nan


# ==========================================================
# HEADER
# ==========================================================

st.markdown("""
<div class="hero">

<div style="font-size:12px;letter-spacing:2px;color:#A9C7FF;font-weight:800;">
BUSINESS INTELLIGENCE DASHBOARD
</div>

<h1>🌙 ZIPPTO NIGHT OWL ANALYTICS</h1>

<p>
Late Night Delivery | Profitability | Customer Behaviour |
Experiment Analysis
</p>

</div>
""", unsafe_allow_html=True)


# ==========================================================
# SIDEBAR FILTERS
# ==========================================================

st.sidebar.title("🎛️ Dashboard Filters")

st.sidebar.caption(
    "Filter the post-launch business performance."
)

cities = sorted(
    since["_city"].dropna().unique().tolist()
)

weeks = sorted(
    since["_week"].dropna().unique().tolist()
)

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

selected_weeks = st.sidebar.multiselect(
    "Select Week",
    weeks,
    default=weeks
)

st.sidebar.markdown("---")

st.sidebar.caption(
    f"Dataset: {orders_path.name}"
)

st.sidebar.caption(
    "Night = 00:00 to 03:59 IST"
)

st.sidebar.caption(
    "Launch date = 28 September 2026"
)


filtered = since[
    since["_city"].isin(selected_cities)
    & since["_period"].isin(selected_periods)
    & since["_week"].isin(selected_weeks)
].copy()


# ==========================================================
# KPI SECTION
# ==========================================================

st.markdown(
    '<div class="section">📊 Executive Overview</div>',
    unsafe_allow_html=True
)

total_orders = len(filtered)

total_gmv = filtered["_gmv"].sum()

net_gmv = filtered["_net_gmv"].sum()

aov = (
    filtered["_gmv"].mean()
    if total_orders else np.nan
)

night_orders = filtered[
    filtered["_period"] == "Night"
]

day_orders = filtered[
    filtered["_period"] == "Day"
]

night_share = (
    len(night_orders) / total_orders * 100
    if total_orders else np.nan
)

on_time = (
    filtered["_on_time"].mean() * 100
    if filtered["_on_time"].notna().any()
    else np.nan
)

margin = (
    filtered["_contribution"].mean()
    if filtered["_contribution"].notna().any()
    else np.nan
)

c1, c2, c3, c4, c5, c6 = st.columns(6)

c1.metric(
    "Delivered Orders",
    f"{total_orders:,}"
)

c2.metric(
    "Total GMV",
    rupees(total_gmv)
)

c3.metric(
    "Net GMV",
    rupees(net_gmv)
)

c4.metric(
    "Average Order Value",
    rupees(aov)
)

c5.metric(
    "Night Order Share",
    percentage(night_share)
)

c6.metric(
    "On-Time Delivery",
    percentage(on_time)
)

st.caption(
    f"Raw rows: {raw_rows:,} | "
    f"Duplicates removed: {duplicate_count:,} | "
    f"Clean delivered orders: {len(base):,} | "
    f"Post-launch orders: {len(since):,}"
)


# ==========================================================
# MAIN DASHBOARD TABS
# ==========================================================

tabs = st.tabs([
    "📊 Overview",
    "🌙 Night vs Day",
    "🏙️ City Analysis",
    "💰 Profitability",
    "👥 Customer Behaviour",
    "🧪 Experiment",
    "🧹 Data Quality",
    "📋 CFO & AI Report",
    "🔎 Data Explorer"
])


# ==========================================================
# TAB 1: OVERVIEW
# ==========================================================

with tabs[0]:

    st.subheader("Business Performance Overview")

    left, right = st.columns(2)

    weekly = (
        filtered.groupby("_week", as_index=False)
        .agg(
            Orders=("_gmv", "size"),
            GMV=("_gmv", "sum"),
            Net_GMV=("_net_gmv", "sum")
        )
    )

    with left:

        st.plotly_chart(
            px.line(
                weekly,
                x="_week",
                y="Orders",
                markers=True,
                title="Weekly Delivered Orders",
                template="plotly_white"
            ),
            use_container_width=True
        )

    with right:

        st.plotly_chart(
            px.bar(
                weekly,
                x="_week",
                y="GMV",
                title="Weekly GMV",
                template="plotly_white",
                color_discrete_sequence=["#3768C9"]
            ),
            use_container_width=True
        )

    city_summary = (
        filtered.groupby("_city", as_index=False)
        .agg(
            Orders=("_gmv", "size"),
            GMV=("_gmv", "sum"),
            Net_GMV=("_net_gmv", "sum")
        )
        .sort_values("Net_GMV", ascending=False)
    )

    st.subheader("City Performance")

    st.dataframe(
        city_summary,
        use_container_width=True,
        hide_index=True
    )


# ==========================================================
# TAB 2: NIGHT VS DAY
# ==========================================================

with tabs[1]:

    st.subheader("Night vs Day Performance")

    comparison = (
        filtered.groupby("_period", as_index=False)
        .agg(
            Orders=("_gmv", "size"),
            GMV=("_gmv", "sum"),
            AOV=("_gmv", "mean"),
            Net_GMV=("_net_gmv", "sum"),
            On_Time=("_on_time", "mean")
        )
    )

    comparison["On_Time"] *= 100

    if cost_available:

        margin_table = (
            filtered.groupby("_period")["_contribution"]
            .mean()
        )

        comparison["Contribution_Per_Order"] = (
            comparison["_period"].map(margin_table)
        )

    st.dataframe(
        comparison.round(2),
        use_container_width=True,
        hide_index=True
    )

    left, right = st.columns(2)

    with left:

        st.plotly_chart(
            px.bar(
                comparison,
                x="_period",
                y="Orders",
                color="_period",
                title="Night vs Day Orders",
                template="plotly_white"
            ),
            use_container_width=True
        )

    with right:

        st.plotly_chart(
            px.bar(
                comparison,
                x="_period",
                y="AOV",
                color="_period",
                title="Night vs Day AOV",
                template="plotly_white"
            ),
            use_container_width=True
        )

    refund_summary = (
        filtered.groupby("_period")
        .apply(
            lambda x: (
                x["_refund"].sum()
                / x["_gmv"].sum() * 100
                if x["_gmv"].sum() else 0
            ),
            include_groups=False
        )
        .rename("Refund Rate %")
        .reset_index()
    )

    st.subheader("Refund Rate")

    st.dataframe(
        refund_summary.round(2),
        use_container_width=True,
        hide_index=True
    )


# ==========================================================
# TAB 3: CITY ANALYSIS
# ==========================================================

with tabs[2]:

    st.subheader("City-wise Business Performance")

    city = (
        filtered.groupby("_city", as_index=False)
        .agg(
            Orders=("_gmv", "size"),
            GMV=("_gmv", "sum"),
            Net_GMV=("_net_gmv", "sum"),
            AOV=("_gmv", "mean")
        )
        .sort_values("Net_GMV", ascending=False)
    )

    st.plotly_chart(
        px.bar(
            city,
            x="_city",
            y="Net_GMV",
            color="_city",
            title="Net GMV by City",
            template="plotly_white"
        ),
        use_container_width=True
    )

    if cost_available:

        city_margin = (
            filtered.groupby("_city", as_index=False)
            .agg(
                Contribution=("_contribution", "mean")
            )
            .sort_values("Contribution")
        )

        st.subheader("Contribution Margin by City")

        st.dataframe(
            city_margin.round(2),
            use_container_width=True,
            hide_index=True
        )

        st.plotly_chart(
            px.bar(
                city_margin,
                x="_city",
                y="Contribution",
                color="Contribution",
                title="Contribution per Order by City",
                template="plotly_white"
            ),
            use_container_width=True
        )


# ==========================================================
# TAB 4: PROFITABILITY
# ==========================================================

with tabs[3]:

    st.subheader("Unit Economics and Contribution Margin")

    if not cost_available:

        st.warning(
            "Complete contribution margin cannot be calculated "
            "because one or more required cost inputs are missing."
        )

        st.write(
            "Required files: cost_rider_by_hour.csv and cost_sheet.json"
        )

        st.write(
            "Required cost fields: rider cost per order, "
            "packaging cost per order and night store cost."
        )

    else:

        st.metric(
            "Average Contribution per Order",
            rupees(filtered["_contribution"].mean())
        )

        hourly = (
            filtered.groupby("_hour", as_index=False)
            .agg(
                Orders=("_gmv", "size"),
                Contribution=("_contribution", "mean")
            )
        )

        st.plotly_chart(
            px.bar(
                hourly,
                x="_hour",
                y="Contribution",
                title="Contribution Margin by Hour",
                template="plotly_white",
                color="Contribution",
                color_continuous_scale="RdYlGn"
            ),
            use_container_width=True
        )

        period_margin = (
            filtered.groupby("_period", as_index=False)
            .agg(
                Contribution=("_contribution", "mean")
            )
        )

        st.plotly_chart(
            px.bar(
                period_margin,
                x="_period",
                y="Contribution",
                color="_period",
                title="Night vs Day Contribution Margin",
                template="plotly_white"
            ),
            use_container_width=True
        )

        st.dataframe(
            filtered.groupby("_city", as_index=False)
            .agg(
                Orders=("_gmv", "size"),
                Average_Contribution=("_contribution", "mean"),
                Total_Contribution=("_contribution", "sum")
            ).round(2),
            use_container_width=True,
            hide_index=True
        )


# ==========================================================
# TAB 5: CUSTOMER BEHAVIOUR
# ==========================================================

with tabs[4]:

    st.subheader("Night Customer Repeat Analysis")

    night = since[
        since["_period"] == "Night"
    ]

    customer_counts = (
        night.groupby(customer_col)
        .size()
    )

    night_customers = len(customer_counts)

    repeat_customers = int(
        (customer_counts >= 2).sum()
    )

    repeat_rate = (
        repeat_customers / night_customers * 100
        if night_customers else np.nan
    )

    a, b, c = st.columns(3)

    a.metric(
        "Night Customers",
        f"{night_customers:,}"
    )

    b.metric(
        "Repeat Customers",
        f"{repeat_customers:,}"
    )

    c.metric(
        "Night Repeat Rate",
        percentage(repeat_rate)
    )

    if len(customer_counts):

        counts = (
            customer_counts
            .rename("Night Orders")
            .reset_index()
        )

        st.plotly_chart(
            px.histogram(
                counts,
                x="Night Orders",
                title="Night Orders per Customer",
                template="plotly_white"
            ),
            use_container_width=True
        )

    night_customer_ids = set(
        night[customer_col].dropna()
    )

    day_customers = since[
        (since["_period"] == "Day")
        & since[customer_col].isin(night_customer_ids)
    ]

    st.metric(
        "Night Customers Also Ordering During Day",
        f"{day_customers[customer_col].nunique():,}"
    )


# ==========================================================
# TAB 6: EXPERIMENT
# ==========================================================

with tabs[5]:

    st.subheader("Free Delivery Experiment Analysis")

    if experiment_path is None:

        st.warning(
            "experiment_assignment.csv was not found."
        )

    else:

        try:

            exp = load_csv(str(experiment_path))

            exp_id = find_col(
                exp,
                ["customer_id", "user_id"]
            )

            group_col = find_col(
                exp,
                [
                    "experiment_group",
                    "group",
                    "variant",
                    "treatment_group",
                    "assignment"
                ]
            )

            if exp_id is None or group_col is None:

                st.error(
                    "Experiment columns not detected."
                )

            else:

                night_counts = (
                    since[since["_period"] == "Night"]
                    .groupby(customer_col)
                    .size()
                    .rename("Night_Orders")
                )

                day_counts = (
                    since[since["_period"] == "Day"]
                    .groupby(customer_col)
                    .size()
                    .rename("Day_Orders")
                )

                users = (
                    exp[[exp_id, group_col]]
                    .drop_duplicates(subset=[exp_id])
                    .set_index(exp_id)
                )

                users = (
                    users.join(night_counts)
                    .join(day_counts)
                    .fillna(0)
                    .reset_index()
                )

                users["Night_Conversion"] = (
                    users["Night_Orders"] > 0
                ).astype(int)

                users["Total_Orders"] = (
                    users["Night_Orders"]
                    + users["Day_Orders"]
                )

                summary = (
                    users.groupby(group_col, as_index=False)
                    .agg(
                        Assigned_Users=(exp_id, "nunique"),
                        Night_Orders=("Night_Orders", "sum"),
                        Orders_Per_User=("Night_Orders", "mean"),
                        Conversion=("Night_Conversion", "mean"),
                        Total_Orders_Per_User=("Total_Orders", "mean")
                    )
                )

                summary["Conversion"] *= 100

                st.dataframe(
                    summary.round(4),
                    use_container_width=True,
                    hide_index=True
                )

                st.plotly_chart(
                    px.bar(
                        summary,
                        x=group_col,
                        y="Orders_Per_User",
                        color=group_col,
                        title="Night Orders per Assigned User",
                        template="plotly_white"
                    ),
                    use_container_width=True
                )

                if len(summary) == 2:

                    groups = users[group_col].dropna().unique()

                    g0 = groups[0]
                    g1 = groups[1]

                    x0 = users.loc[
                        users[group_col] == g0,
                        "Night_Orders"
                    ].to_numpy()

                    x1 = users.loc[
                        users[group_col] == g1,
                        "Night_Orders"
                    ].to_numpy()

                    lift = (
                        (x1.mean() / x0.mean()) - 1
                    ) * 100 if x0.mean() else np.nan

                    difference = x1.mean() - x0.mean()

                    st.metric(
                        "Relative Lift",
                        percentage(lift)
                    )

                    st.metric(
                        "Difference in Night Orders/User",
                        f"{difference:+.4f}"
                    )

                    st.caption(
                        f"Comparison: {g1} versus {g0}. "
                        "Confirm treatment and control labels "
                        "before interpreting the lift."
                    )

        except Exception as exc:

            st.error(
                f"Experiment analysis error: {exc}"
            )


# ==========================================================
# TAB 7: DATA QUALITY
# ==========================================================

with tabs[6]:

    st.subheader("Data Cleaning and Quality Audit")

    utc_count = int(
        raw[date_col]
        .astype("string")
        .str.contains(
            r"(Z|[+-]\d{2}:?\d{2})$",
            case=False,
            regex=True,
            na=False
        )
        .sum()
    )

    quality = pd.DataFrame({

        "Data Quality Check": [
            "Raw order rows",
            "Duplicate order rows removed",
            "Invalid timestamps removed",
            "Rows with UTC/offset timestamps",
            "Negative GMV rows reviewed",
            "Test orders excluded",
            "Clean delivered orders",
            "Delivered orders since launch"
        ],

        "Count": [
            raw_rows,
            duplicate_count,
            invalid_dates,
            utc_count,
            negative_rows,
            int(test_mask.sum()),
            len(base),
            len(since)
        ]

    })

    st.dataframe(
        quality,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Cleaning decisions")

    st.write("""
    1. Duplicate order IDs were removed, keeping the first occurrence.
    2. City spellings were standardized.
    3. Timestamps with timezone offsets were converted to IST.
    4. Timezone-naive timestamps were assumed to be IST.
    5. Negative GMV rows were reviewed as refund records.
    6. Test orders were excluded.
    7. Only delivered orders were included in the final business analysis.
    """)

    st.info(
        f"Timestamp column detected: {date_col}"
    )

    st.info(
        f"City column detected: {city_col}"
    )

    st.info(
        f"GMV column detected: {gmv_col}"
    )

    st.subheader("City Standardization")

    st.dataframe(
        df["_city"]
        .value_counts()
        .rename_axis("City")
        .reset_index(name="Rows"),
        use_container_width=True,
        hide_index=True
    )


# ==========================================================
# TAB 8: CFO AND AI REPORT
# ==========================================================

with tabs[7]:

    st.subheader("CFO Executive Decision Memo")

    if cost_available:

        night_margin = (
            since.loc[
                since["_period"] == "Night",
                "_contribution"
            ].mean()
        )

        day_margin = (
            since.loc[
                since["_period"] == "Day",
                "_contribution"
            ].mean()
        )

    else:

        night_margin = np.nan
        day_margin = np.nan

    st.markdown("""
    ### Business Decision

    Do not expand late-night operations based only on order growth.
    Evaluate contribution margin, customer repeat behaviour and
    the randomized free-delivery experiment before making
    a scale-up decision.
    """)

    st.markdown("### Evidence")

    st.write(
        f"1. Delivered orders after launch: {len(since):,}"
    )

    st.write(
        f"2. Night order share: "
        f"{percentage(len(since[since['_period']=='Night']) / len(since) * 100 if len(since) else np.nan)}"
    )

    st.write(
        f"3. Night contribution per order: {rupees(night_margin)}"
    )

    st.markdown("### Key Risks")

    st.write("""
    - UTC and IST timestamp misclassification.
    - Incorrect allocation of fixed night-store costs.
    - Refunds stored as negative GMV rows.
    - Experiment randomization imbalance.
    - Novelty effects in early experiment weeks.
    - Missing cost or customer assignment records.
    """)

    st.markdown("### AI Judgment")

    st.write("""
    AI was used to assist with data cleaning logic, schema detection,
    Python code development, visualization design and debugging.

    Validation was performed using CSV header checks, row counts,
    duplicate checks and independent metric reconciliation.

    One important limitation: AI-generated column mappings and
    assumptions about refund and cost fields must be verified against
    the source data before submission. AI output is not a substitute
    for independent financial validation.
    """)

    st.markdown("### Final Recommendation")

    if pd.notna(night_margin):

        if night_margin > 0:

            st.success(
                "Night contribution is positive in the selected data. "
                "Evaluate controlled expansion after validating "
                "incremental demand and experiment results."
            )

        else:

            st.warning(
                "Night contribution is negative in the selected data. "
                "Investigate rider and store costs before expansion."
            )

    else:

        st.warning(
            "Contribution margin cannot be confirmed because "
            "required cost data is missing."
        )


# ==========================================================
# TAB 9: DATA EXPLORER
# ==========================================================

with tabs[8]:

    st.subheader("Order-Level Data Explorer")

    visible_columns = [
        order_col,
        customer_col,
        city_col,
        date_col,
        status_col,
        gmv_col,
        discount_col,
        refund_col,
        promised_col,
        delivered_min_col
    ]

    visible_columns = [
        c for c in visible_columns
        if c is not None and c in filtered.columns
    ]

    details = filtered[visible_columns].copy()

    details["Period"] = filtered["_period"]

    details["Week"] = filtered["_week"]

    details["Net GMV"] = filtered["_net_gmv"]

    st.dataframe(
        details.head(2000),
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇ Download Filtered Orders CSV",
        details.to_csv(index=False).encode("utf-8"),
        file_name="zippto_filtered_orders.csv",
        mime="text/csv"
    )


# ==========================================================
# FOOTER
# ==========================================================

st.markdown("---")

st.markdown("""
<div style="text-align:center;color:#64748B;font-size:12px;">

<strong>ZIPPTO NIGHT OWL ANALYTICS</strong><br>

Power BI Inspired Business Intelligence Dashboard<br>

Built using Python • Pandas • Plotly • Streamlit

</div>
""", unsafe_allow_html=True)
