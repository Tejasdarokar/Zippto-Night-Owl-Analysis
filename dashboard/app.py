
from pathlib import Path
import json
import pandas as pd
import streamlit as st
import plotly.express as px

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Zippto | Night Owl BI",
    page_icon="🌙",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Dataset"
LAUNCH = pd.Timestamp("2026-09-28", tz="Asia/Kolkata")

# --------------------------------------------------
# PROFESSIONAL POWER BI STYLE
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #F3F6FB;
    color: #17243A;
}

.block-container {
    max-width: 1500px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: #101B33;
}

[data-testid="stSidebar"] * {
    color: #EAF0FA !important;
}

.hero {
    background: linear-gradient(115deg,#101B33,#1C3564 60%,#315DCE);
    padding: 28px 32px;
    border-radius: 18px;
    color: white;
    margin-bottom: 22px;
    box-shadow: 0 10px 30px #1a315322;
}

.hero h1 {
    font-family: Manrope,sans-serif;
    font-size: 30px;
    font-weight: 800;
    color: white;
    margin: 0;
}

.hero p {
    color: #D5E2FA;
    margin: 7px 0 0;
    font-size: 13px;
}

.pill {
    display: inline-block;
    background: #ffffff20;
    border: 1px solid #ffffff40;
    border-radius: 20px;
    padding: 5px 11px;
    font-size: 10px;
    letter-spacing: 1px;
    margin-bottom: 12px;
}

.kpi {
    background: white;
    border: 1px solid #E4EAF3;
    border-radius: 14px;
    padding: 17px 18px;
    min-height: 112px;
    box-shadow: 0 4px 14px #1c30520a;
}

.kpi-label {
    font-size: 10px;
    font-weight: 800;
    color: #75839A;
    letter-spacing: .8px;
    text-transform: uppercase;
}

.kpi-value {
    font-family: Manrope,sans-serif;
    font-size: 25px;
    font-weight: 800;
    color: #172A4A;
    margin-top: 8px;
}

.kpi-note {
    font-size: 11px;
    color: #8A97AA;
    margin-top: 5px;
}

.section {
    font-family: Manrope,sans-serif;
    font-size: 18px;
    font-weight: 800;
    color: #1A2B49;
    margin: 18px 0 10px;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #E4EAF3;
    border-radius: 10px;
    overflow: hidden;
}

.stTabs [data-baseweb="tab"] {
    background: #E8EEF8;
    border-radius: 8px 8px 0 0;
    padding: 9px 14px;
}

.stTabs [aria-selected="true"] {
    background: white !important;
    color: #2856B6 !important;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

@st.cache_data(show_spinner="Loading source data...")
def load_data():

    required_files = [
        "orders.csv",
        "stores.csv",
        "experiment_assignment.csv",
        "cost_rider_by_hour.csv",
        "cost_sheet.json"
    ]

    for filename in required_files:
        if not (DATA / filename).exists():
            raise FileNotFoundError(
                f"Missing dataset file: {filename}"
            )

    orders = pd.read_csv(
        DATA / "orders.csv",
        sep=None,
        engine="python"
    )

    stores = pd.read_csv(
        DATA / "stores.csv",
        sep=None,
        engine="python"
    )

    experiment = pd.read_csv(
        DATA / "experiment_assignment.csv",
        sep=None,
        engine="python"
    )

    rider = pd.read_csv(
        DATA / "cost_rider_by_hour.csv",
        sep=None,
        engine="python"
    )

    with open(
        DATA / "cost_sheet.json",
        encoding="utf-8"
    ) as f:
        costs = json.load(f)

    return orders, stores, experiment, rider, costs


try:
    orders, stores, experiment, rider_cost, costs = load_data()

except Exception as e:
    st.error(f"Dataset loading error: {e}")
    st.stop()


# --------------------------------------------------
# DATA VALIDATION
# --------------------------------------------------

needed = [
    "order_id",
    "customer_id",
    "store_id",
    "city",
    "created_at",
    "status",
    "gmv",
    "discount",
    "delivery_fee",
    "promised_minutes",
    "delivered_minutes",
    "is_test"
]

missing = [
    col for col in needed
    if col not in orders.columns
]

if missing:
    st.error(
        f"orders.csv is missing columns: {missing}"
    )
    st.stop()


# --------------------------------------------------
# DATA CLEANING
# --------------------------------------------------

raw_rows = len(orders)

df = orders.copy()

duplicate_rows = int(
    df.duplicated("order_id").sum()
)

df = df.drop_duplicates(
    "order_id"
).copy()

aliases = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "blr": "Bengaluru",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "gurgaon": "Gurugram",
    "gurugram": "Gurugram",
    "ggn": "Gurugram",
    "hyd": "Hyderabad",
    "hyderabad": "Hyderabad"
}

df["city"] = (
    df["city"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map(aliases)
    .fillna(
        df["city"]
        .astype(str)
        .str.strip()
        .str.title()
    )
)

raw_ts = df["created_at"].astype(str).str.strip()

utc_rows = int(
    raw_ts.str.contains(
        r"Z$|\+00:00$",
        regex=True,
        na=False
    ).sum()
)


def to_ist(value):

    x = pd.to_datetime(
        value,
        errors="coerce"
    )

    if pd.isna(x):
        return pd.NaT

    if x.tzinfo is None:
        return x.tz_localize("Asia/Kolkata")

    return x.tz_convert("Asia/Kolkata")


df["created_at"] = raw_ts.map(to_ist)

invalid_timestamps = int(
    df["created_at"].isna().sum()
)

df = df.dropna(
    subset=["created_at"]
).copy()

for col in [
    "gmv",
    "discount",
    "delivery_fee",
    "promised_minutes",
    "delivered_minutes"
]:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

df["is_test"] = (
    df["is_test"]
    .astype(str)
    .str.lower()
    .isin(["true", "1", "yes"])
)

df = df[
    (df["status"].astype(str).str.upper() == "DELIVERED")
    & (~df["is_test"])
].copy()

df["hour"] = df["created_at"].dt.hour

df["period"] = df["hour"].between(
    0, 3
).map({
    True: "Night",
    False: "Day"
})

df["week_start"] = (
    df["created_at"]
    .dt.tz_localize(None)
    .dt.to_period("W")
    .dt.start_time
)


# --------------------------------------------------
# UNIT ECONOMICS
# --------------------------------------------------

delivered_all = df[
    df["created_at"] >= LAUNCH
].copy()

rider_map = pd.to_numeric(
    rider_cost.set_index("hour")[
        "rider_cost_per_order"
    ],
    errors="coerce"
)

delivered_all["rider_cost"] = (
    delivered_all["hour"]
    .map(rider_map)
    .fillna(0)
)

packaging_cost = float(
    costs["packaging_cost_per_order"]
)

margin_rate = float(
    costs["gross_margin_on_goods"]
)

delivered_all["packaging_cost"] = packaging_cost

delivered_all["net_revenue"] = (
    (
        delivered_all["gmv"]
        - delivered_all["discount"]
    ) * margin_rate
    + delivered_all["delivery_fee"]
)

delivered_all["store_cost"] = 0.0

enabled_ids = set(
    stores.loc[
        stores["night_enabled"]
        .astype(str)
        .str.lower()
        .isin(["true", "1", "yes"]),
        "store_id"
    ].astype(str)
)

night_enabled = delivered_all[
    (delivered_all["period"] == "Night")
    & delivered_all["store_id"].astype(str).isin(enabled_ids)
]

for (sid, day), group in night_enabled.groupby(
    [
        "store_id",
        night_enabled["created_at"].dt.date
    ]
):

    delivered_all.loc[
        group.index,
        "store_cost"
    ] = (
        float(
            costs[
                "night_store_cost_per_store_per_night_inr"
            ]
        ) / len(group)
    )

delivered_all["contribution"] = (
    delivered_all["net_revenue"]
    - delivered_all["rider_cost"]
    - delivered_all["packaging_cost"]
    - delivered_all["store_cost"]
)

delivered_all["on_time"] = (
    delivered_all["delivered_minutes"].notna()
    & delivered_all["promised_minutes"].notna()
    & (
        delivered_all["delivered_minutes"]
        <= delivered_all["promised_minutes"]
    )
)


# --------------------------------------------------
# SIDEBAR FILTERS
# --------------------------------------------------

st.sidebar.markdown("## 🌙 ZIPPTO BI")
st.sidebar.caption("NIGHT OWL · EXECUTIVE ANALYTICS")
st.sidebar.markdown("---")

if delivered_all.empty:
    st.error("No delivered orders available after cleaning.")
    st.stop()

min_date = delivered_all["created_at"].min().date()
max_date = delivered_all["created_at"].max().date()

dates = st.sidebar.date_input(
    "Order date",
    value=(max(min_date, LAUNCH.date()), max_date),
    min_value=min_date,
    max_value=max_date
)

if isinstance(dates, (tuple, list)) and len(dates) == 2:
    start_date, end_date = dates
else:
    start_date, end_date = min_date, max_date

cities = sorted(
    delivered_all["city"].dropna().unique().tolist()
)

sel_cities = st.sidebar.multiselect(
    "City",
    cities,
    default=cities
)

sel_periods = st.sidebar.multiselect(
    "Hour band",
    ["Night", "Day"],
    default=["Night", "Day"]
)

groups = (
    sorted(
        experiment["experiment_group"]
        .dropna()
        .astype(str)
        .unique()
    )
    if "experiment_group" in experiment.columns
    else []
)

sel_groups = (
    st.sidebar.multiselect(
        "Experiment group",
        groups,
        default=groups
    )
    if groups else []
)


# --------------------------------------------------
# APPLY FILTERS
# --------------------------------------------------

base = delivered_all[
    delivered_all["created_at"].dt.date.between(
        start_date,
        end_date
    )
    & delivered_all["city"].isin(sel_cities)
    & delivered_all["period"].isin(sel_periods)
].copy()

if sel_groups:

    expmap = experiment[
        ["customer_id", "experiment_group"]
    ].drop_duplicates("customer_id")

    base = base.merge(
        expmap,
        on="customer_id",
        how="left"
    )

    base = base[
        base["experiment_group"]
        .astype(str)
        .isin(sel_groups)
    ].copy()


# --------------------------------------------------
# DASHBOARD HEADER
# --------------------------------------------------

st.markdown(
    """
    <div class="hero">
        <div class="pill">
            EXECUTIVE PERFORMANCE OVERVIEW · 2026
        </div>
        <h1>🌙 Zippto Night Owl Analytics</h1>
        <p>
            Late-night delivery performance, unit economics
            and customer behaviour across four cities.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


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


# --------------------------------------------------
# EXECUTIVE KPI CARDS
# --------------------------------------------------

night_n = int(
    (base["period"] == "Night").sum()
)

night_share = (
    night_n / len(base) * 100
    if len(base) else 0
)

avg_margin = (
    base["contribution"].mean()
    if len(base) else 0
)

ontime = (
    base["on_time"].mean() * 100
    if len(base) else 0
)

cols = st.columns(5)

items = [
    (
        "DELIVERED ORDERS",
        f"{len(base):,}",
        "Cleaned delivered orders"
    ),
    (
        "TOTAL GMV",
        f"₹{base.gmv.sum():,.0f}",
        "Before refund adjustments"
    ),
    (
        "AVERAGE ORDER VALUE",
        f"₹{base.gmv.mean():,.2f}" if len(base) else "₹0",
        "Average GMV per order"
    ),
    (
        "NIGHT ORDER SHARE",
        f"{night_share:.1f}%",
        f"{night_n:,} night orders"
    ),
    (
        "CONTRIBUTION / ORDER",
        f"₹{avg_margin:,.2f}" if pd.notna(avg_margin) else "—",
        "Modelled contribution"
    )
]

for col, (label, value, note) in zip(cols, items):

    with col:
        metric(label, value, note)


# --------------------------------------------------
# DASHBOARD TABS
# --------------------------------------------------

st.markdown(
    '<div class="section">Business performance</div>',
    unsafe_allow_html=True
)

t1, t2, t3, t4, t5 = st.tabs([
    "📊 Overview",
    "💰 Unit economics",
    "👥 Customers",
    "🧪 Experiment",
    "🧹 Data quality"
])


# ==================================================
# TAB 1: OVERVIEW
# ==================================================

with t1:

    left, right = st.columns([1.5, 1])

    with left:

        st.markdown("#### Weekly order trend")

        trend = (
            base.groupby(["week_start", "period"])
            .size()
            .reset_index(name="Orders")
        )

        if len(trend):

            fig = px.line(
                trend,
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
                height=320,
                margin=dict(l=10, r=10, t=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="white",
                legend_title_text=""
            )

            fig.update_xaxes(showgrid=False, title="")
            fig.update_yaxes(gridcolor="#E8EDF5")

            st.plotly_chart(
                fig,
                width="stretch"
            )

        else:
            st.info("No orders for selected filters.")

    with right:

        st.markdown("#### Night / day mix")

        mix = (
            base.groupby("period")
            .size()
            .reset_index(name="Orders")
        )

        if len(mix):

            fig = px.pie(
                mix,
                names="period",
                values="Orders",
                hole=.66,
                color="period",
                color_discrete_map={
                    "Night": "#F39B43",
                    "Day": "#315DCE"
                }
            )

            fig.update_layout(
                height=320,
                margin=dict(l=5, r=5, t=10, b=5),
                paper_bgcolor="rgba(0,0,0,0)"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

    # CITY SCORECARD

    st.markdown("#### City scorecard")

    city = (
        base.groupby("city")
        .agg(
            Orders=("order_id", "count"),
            GMV=("gmv", "sum"),
            AOV=("gmv", "mean"),
            Contribution_per_order=("contribution", "mean"),
            On_time_pct=("on_time", "mean")
        )
        .reset_index()
        .sort_values("GMV", ascending=False)
    )

    if len(city):

        city["On_time_pct"] *= 100

        a, b = st.columns([1.2, 1])

        with a:

            fig = px.bar(
                city,
                x="city",
                y="GMV",
                text_auto=".2s",
                color="GMV",
                color_continuous_scale=[
                    "#B8C9F2",
                    "#244EA5"
                ]
            )

            fig.update_layout(
                height=300,
                margin=dict(l=5, r=5, t=10, b=5),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="white",
                coloraxis_showscale=False
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

        with b:

            st.dataframe(
                city,
                width="stretch",
                hide_index=True
            )

    # --------------------------------------------------
    # INTERACTIVE GEOGRAPHIC MAP
    # --------------------------------------------------

    st.markdown("#### 🗺️ Geographic performance map")

    city_coords = pd.DataFrame([
        {
            "city": "Bengaluru",
            "lat": 12.9716,
            "lon": 77.5946
        },
        {
            "city": "Mumbai",
            "lat": 19.0760,
            "lon": 72.8777
        },
        {
            "city": "Gurugram",
            "lat": 28.4595,
            "lon": 77.0266
        },
        {
            "city": "Hyderabad",
            "lat": 17.3850,
            "lon": 78.4867
        }
    ])

    map_data = city.merge(
        city_coords,
        on="city",
        how="inner"
    )

    if not map_data.empty:

        map_data["GMV_label"] = map_data[
            "GMV"
        ].map(lambda x: f"₹{x:,.0f}")

        # scatter_geo avoids the older Mapbox API issue.

        fig_map = px.scatter_geo(
            map_data,
            lat="lat",
            lon="lon",
            size="Orders",
            color="Contribution_per_order",
            hover_name="city",
            hover_data={
                "Orders": ":,",
                "GMV_label": True,
                "AOV": ":.2f",
                "Contribution_per_order": ":.2f",
                "On_time_pct": ":.1f",
                "lat": False,
                "lon": False
            },
            color_continuous_scale=[
                "#D95B5B",
                "#F2B35D",
                "#2D9D78"
            ],
            size_max=34,
            projection="natural earth",
            scope="asia",
            title="City-level order volume and contribution margin"
        )

        fig_map.update_geos(
            center={
                "lat": 20.2,
                "lon": 78.5
            },
            projection_scale=4.2,
            showcountries=True,
            countrycolor="#B9C5D6",
            showland=True,
            landcolor="#F2F5FA",
            showocean=True,
            oceancolor="#E7EFF9",
            showcoastlines=True,
            coastlinecolor="#B9C5D6"
        )

        fig_map.update_layout(
            height=470,
            margin=dict(l=0, r=0, t=45, b=0),
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="#263650",
            coloraxis_colorbar_title="₹ / order"
        )

        st.plotly_chart(
            fig_map,
            width="stretch"
        )

        st.caption(
            "Approximate city-centre locations. "
            "Markers represent city-level metrics, "
            "not individual stores or customers."
        )

    else:

        st.info(
            "No mapped city data matches current filters."
        )


# ==================================================
# TAB 2: UNIT ECONOMICS
# ==================================================

with t2:

    st.markdown("#### Contribution margin build-up")

    econ = (
        base.groupby("period")
        .agg(
            Orders=("order_id", "count"),
            Net_revenue=("net_revenue", "sum"),
            Rider_cost=("rider_cost", "sum"),
            Packaging_cost=("packaging_cost", "sum"),
            Store_cost=("store_cost", "sum"),
            Total_contribution=("contribution", "sum"),
            Contribution_per_order=("contribution", "mean")
        )
        .reset_index()
    )

    st.dataframe(
        econ,
        width="stretch",
        hide_index=True
    )

    if len(econ):

        fig = px.bar(
            econ,
            x="period",
            y="Contribution_per_order",
            color="period",
            color_discrete_map={
                "Night": "#F39B43",
                "Day": "#315DCE"
            },
            text_auto=".2f"
        )

        fig.add_hline(
            y=0,
            line_dash="dash",
            line_color="#D64B4B"
        )

        fig.update_layout(
            height=320,
            showlegend=False,
            margin=dict(l=8, r=8, t=12, b=8),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="white"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    st.caption(
        "Store cost is allocated across observed orders "
        "at enabled store-nights. Zero-order store-nights "
        "must be separately included for fully loaded economics."
    )

    st.markdown("#### Hourly contribution per order")

    hourly = (
        base.groupby("hour")
        .agg(
            Orders=("order_id", "count"),
            Contribution_per_order=("contribution", "mean")
        )
        .reset_index()
    )

    if len(hourly):

        fig = px.bar(
            hourly,
            x="hour",
            y="Contribution_per_order",
            color="Contribution_per_order",
            color_continuous_scale=[
                "#D95B5B",
                "#F2B35D",
                "#2D9D78"
            ]
        )

        fig.add_hline(
            y=0,
            line_dash="dash",
            line_color="#7D8798"
        )

        fig.update_layout(
            height=290,
            coloraxis_showscale=False,
            margin=dict(l=8, r=8, t=10, b=8),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="white"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )


# ==================================================
# TAB 3: CUSTOMER ANALYTICS
# ==================================================

with t3:

    night_c = (
        base[base.period == "Night"]
        .groupby("customer_id")
        .size()
    )

    repeat = (
        night_c.ge(2).mean() * 100
        if len(night_c) else 0
    )

    a, b, c = st.columns(3)

    with a:
        metric(
            "NIGHT REPEAT RATE",
            f"{repeat:.1f}%",
            "Night customers with 2+ orders"
        )

    with b:
        metric(
            "NIGHT CUSTOMERS",
            f"{len(night_c):,}",
            "Unique night customers"
        )

    with c:
        metric(
            "DAY CUSTOMERS",
            f"{base[base.period == 'Day'].customer_id.nunique():,}",
            "Unique day customers"
        )

    cust = (
        base.groupby(["customer_id", "period"])
        .size()
        .reset_index(name="Orders")
    )

    if len(cust):

        fig = px.histogram(
            cust,
            x="Orders",
            color="period",
            barmode="overlay",
            color_discrete_map={
                "Night": "#F39B43",
                "Day": "#315DCE"
            }
        )

        fig.update_layout(
            height=320,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="white"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )


# ==================================================
# TAB 4: EXPERIMENT ANALYSIS
# ==================================================

with t4:

    st.markdown(
        "#### Randomised free-delivery experiment"
    )

    if "experiment_group" in experiment.columns:

        assigned = (
            experiment[
                ["customer_id", "experiment_group"]
            ]
            .drop_duplicates("customer_id")
        )

        exp = delivered_all.merge(
            assigned,
            on="customer_id",
            how="right"
        )

        exp["night_order"] = (
            exp["period"] == "Night"
        )

        summary = (
            exp.groupby("experiment_group")
            .agg(
                Assigned_users=("customer_id", "nunique"),
                Night_orders=("night_order", "sum"),
                All_orders=("order_id", "count"),
                Night_GMV=(
                    "gmv",
                    lambda s: s[
                        exp.loc[s.index, "night_order"]
                    ].sum()
                )
            )
            .reset_index()
        )

        summary["Night_orders_per_user"] = (
            summary["Night_orders"]
            / summary["Assigned_users"]
        )

        st.dataframe(
            summary,
            width="stretch",
            hide_index=True
        )

        st.info(
            "Descriptive experiment readout only. "
            "Randomisation balance, confidence intervals, "
            "statistical significance and weekly novelty "
            "effects must be evaluated before making causal claims."
        )

    else:

        st.warning(
            "experiment_group column not found."
        )


# ==================================================
# TAB 5: DATA QUALITY
# ==================================================

with t5:

    st.markdown("#### Data quality checks")

    quality = pd.DataFrame({
        "Check": [
            "Raw order rows",
            "Duplicate order IDs removed",
            "UTC timestamp rows",
            "Invalid timestamps removed",
            "Cleaned delivered non-test orders since launch"
        ],
        "Rows": [
            raw_rows,
            duplicate_rows,
            utc_rows,
            invalid_timestamps,
            len(delivered_all)
        ]
    })

    st.dataframe(
        quality,
        width="stretch",
        hide_index=True
    )

    st.markdown("#### Definitions")

    st.write(
        "**Night:** 00:00–03:59 IST"
    )

    st.write(
        "**Launch:** 28 September 2026"
    )

    st.write(
        "**Delivery SLA:** delivered minutes "
        "less than or equal to promised minutes."
    )

    st.write(
        "**City values:** aliases such as Blr/Bangalore, "
        "Bombay, Gurgaon and Hyd are standardised."
    )


# ==================================================
# FOOTER AND DATA DOWNLOAD
# ==================================================

st.markdown("---")

st.caption(
    "ZIPPTO NIGHT OWL | POWER BI-INSPIRED "
    "EXECUTIVE DASHBOARD | Python | Pandas | "
    "Plotly | Streamlit"
)

st.download_button(
    "⬇ Download filtered order data",
    base.to_csv(index=False).encode("utf-8"),
    "zippto_filtered_orders.csv",
    "text/csv"
)
