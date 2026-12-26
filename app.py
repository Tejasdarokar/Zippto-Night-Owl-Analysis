from pathlib import Path
import re
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

# ------------------------------------------------------------
# Zippto Night Owl Analytics — robust, map-free Streamlit app
# ------------------------------------------------------------
st.set_page_config(page_title="Zippto Night Owl Analytics", page_icon="🌙", layout="wide")
ROOT = Path(__file__).resolve().parents[1]
LAUNCH_DATE = pd.Timestamp("2026-09-28", tz="Asia/Kolkata")

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1500px;}
[data-testid="stMetric"] {background:#ffffff; border:1px solid #e6eaf0; padding:14px 16px; border-radius:12px;}
[data-testid="stSidebar"] {background:#f6f8fb;}
h1,h2,h3 {letter-spacing:-.3px;}
</style>
""", unsafe_allow_html=True)


def norm(value):
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def find_col(frame, aliases, required=False, label="column"):
    """Find a column using normalized exact aliases, then conservative contains match."""
    if frame is None or frame.empty and len(frame.columns) == 0:
        if required:
            raise ValueError(f"Cannot find {label}: the input file has no columns.")
        return None
    lookup = {norm(c): c for c in frame.columns}
    for alias in aliases:
        if norm(alias) in lookup:
            return lookup[norm(alias)]
    # Conservative fallback: alias must be a substantial token in the column name.
    for alias in aliases:
        a = norm(alias)
        if len(a) >= 6:
            for n, original in lookup.items():
                if a in n or n in a:
                    return original

    # Timestamp fallback: some source versions use non-standard names such as
    # order_placed_ist, placed_ts, created_time_utc, or purchase_datetime.
    # First inspect likely column names, then verify that their values parse as dates.
    if "timestamp" in label.lower() or "date" in label.lower():
        likely = []
        for original in frame.columns:
            n = norm(original)
            if any(token in n for token in (
                "date", "time", "timestamp", "datetime", "created",
                "placed", "orderdt", "ordered", "orderat", "epoch", "unix", "ts"
            )):
                likely.append(original)
        best_col, best_score = None, 0.0
        for original in likely:
            sample = frame[original].dropna().astype(str).head(200)
            if sample.empty:
                continue
            try:
                parsed = pd.to_datetime(sample, errors="coerce", format="mixed", utc=True)
                score = float(parsed.notna().mean())
            except (TypeError, ValueError, OverflowError):
                score = 0.0
            if score > best_score:
                best_col, best_score = original, score
        if best_col is not None and best_score >= 0.70:
            return best_col

    if required:
        raise ValueError(
            f"Could not identify {label}. Available columns: {', '.join(map(str, frame.columns))}. "
            f"Expected one of: {', '.join(aliases)}."
        )
    return None


def locate_data_file(names, preferred=()):
    roots = [ROOT / "Dataset", ROOT / "dataset", ROOT / "data" / "raw", ROOT / "data", ROOT]
    candidates = []
    for folder in roots:
        if folder.exists():
            for p in folder.rglob("*.csv"):
                if p not in candidates:
                    candidates.append(p)
    # Prefer matching file names before scanning headers.
    for p in candidates:
        if p.name.lower() in [x.lower() for x in preferred]:
            return p
    for p in candidates:
        if any(norm(x) in norm(p.stem) for x in names):
            return p
    return None


@st.cache_data(show_spinner=False)
def read_csv_path(path_string):
    return pd.read_csv(path_string, low_memory=False)


def parse_mixed_ist(series):
    """Parse explicit UTC/offset timestamps correctly; treat naive timestamps as IST."""
    values = []
    for value in series.astype("string"):
        if pd.isna(value) or not str(value).strip():
            values.append(pd.NaT)
            continue
        raw = str(value).strip()
        has_tz = bool(re.search(r"(Z|[+-]\d{2}:?\d{2})$", raw, flags=re.I))
        try:
            ts = pd.Timestamp(raw)
            if ts.tzinfo is None:
                ts = ts.tz_localize("Asia/Kolkata", ambiguous="NaT", nonexistent="shift_forward")
            else:
                ts = ts.tz_convert("Asia/Kolkata")
            values.append(ts)
        except Exception:
            values.append(pd.NaT)
    return pd.Series(pd.to_datetime(values, errors="coerce", utc=True), index=series.index).dt.tz_convert("Asia/Kolkata")


def read_optional_csv(name_tokens, preferred=()):
    path = locate_data_file(name_tokens, preferred)
    if path is None:
        return None, None
    try:
        return read_csv_path(str(path)), path
    except Exception:
        return None, path


st.title("🌙 Zippto Night Owl Analytics")
st.caption("Late-night delivery business intelligence | Night = 00:00–03:59 IST | Launch date = 28 September 2026")

orders_path = locate_data_file(["orders", "all data"], ["orders.csv", "all data.csv"])
if orders_path is None:
    st.error("Orders CSV not found. Upload `orders.csv` or `all data.csv` inside the repository's `Dataset/` folder.")
    st.code("Repository structure:\nZippto-Night-Owl-Analysis/\n  dashboard/app.py\n  requirements.txt\n  Dataset/orders.csv\n  Dataset/cost_rider_by_hour.csv\n  Dataset/customers.csv\n  Dataset/experiment_assignment.csv\n  Dataset/stores.csv")
    st.stop()

try:
    raw = read_csv_path(str(orders_path))
except Exception as exc:
    st.error(f"Could not read orders file: {exc}")
    st.stop()

if raw.empty:
    st.error("The orders CSV is empty.")
    st.stop()

# Identify source fields using aliases because the provided CSV headers may differ.
try:
    order_col = find_col(raw, ["order_id", "orderid", "id", "order_number"], False, "order ID")
    customer_col = find_col(raw, ["customer_id", "customerid", "user_id", "userid", "customer"], False, "customer ID")
    city_col = find_col(raw, ["city", "city_name", "delivery_city"], False, "city")
    date_col = find_col(raw, ["created_at", "order_time", "order_timestamp", "ordered_at", "timestamp", "order_date", "order_datetime", "order_date_time", "created_on", "order_created_at", "datetime", "date", "order_placed_at", "order_placed_ist", "placed_at", "placed_time", "placed_ts", "created_time", "created_at_ist", "created_at_utc", "order_ts", "order_ts_utc", "purchase_datetime", "epoch", "unix_timestamp"], True, "order timestamp")
    status_col = find_col(raw, ["status", "order_status", "delivery_status"], False, "order status")
    gmv_col = find_col(raw, ["gmv", "order_value", "gross_merchandise_value", "subtotal", "order_amount", "amount"], True, "GMV")
    discount_col = find_col(raw, ["discount_amount", "discount", "promo_discount", "coupon_discount", "discount_value"], False, "discount")
    refund_col = find_col(raw, ["refund_amount", "refunded_amount", "refund_gmv", "refund", "refund_value"], False, "refund")
    promised_col = find_col(raw, ["promised_minutes", "promised_delivery_minutes", "sla_minutes", "promised_time_minutes"], False, "promised minutes")
    delivered_minutes_col = find_col(raw, ["delivered_minutes", "delivery_minutes", "actual_delivery_minutes", "actual_minutes", "delivery_duration_minutes"], False, "actual delivery minutes")
    delivered_at_col = find_col(raw, ["delivered_at", "delivery_timestamp", "actual_delivery_time"], False, "delivered timestamp")
    test_col = find_col(raw, ["is_test", "test_order", "is_dummy", "test"], False, "test flag")
except ValueError as exc:
    st.error(str(exc))
    st.info("Open the orders CSV in GitHub and check the first row (column headers). This app supports common naming variations but cannot infer an unrelated field safely.")
    st.stop()

# Clean and standardize.
df = raw.copy()
raw_count = len(df)
duplicate_count = 0
if order_col:
    duplicate_count = int(df.duplicated(subset=[order_col], keep="first").sum())
    df = df.drop_duplicates(subset=[order_col], keep="first").copy()
else:
    duplicate_count = int(df.duplicated(keep="first").sum())
    df = df.drop_duplicates(keep="first").copy()

df["_placed_ist"] = parse_mixed_ist(df[date_col])
invalid_timestamp_count = int(df["_placed_ist"].isna().sum())
df = df.dropna(subset=["_placed_ist"]).copy()
df["_hour"] = df["_placed_ist"].dt.hour
df["_period"] = np.where(df["_hour"].between(0, 3), "Night", "Day")
df["_week"] = df["_placed_ist"].dt.strftime("%G-W%V")
df["_since_launch"] = df["_placed_ist"] >= LAUNCH_DATE

df["_gmv"] = pd.to_numeric(df[gmv_col], errors="coerce").fillna(0)
df["_discount"] = pd.to_numeric(df[discount_col], errors="coerce").fillna(0) if discount_col else 0.0
df["_refund"] = pd.to_numeric(df[refund_col], errors="coerce").fillna(0) if refund_col else 0.0
negative_gmv_count = int((df["_gmv"] < 0).sum())
# Negative GMV rows are treated as refunds and excluded from delivered order counts.
df.loc[df["_gmv"] < 0, "_refund"] += df.loc[df["_gmv"] < 0, "_gmv"].abs()

if city_col:
    city_map = {
        "bangalore": "Bengaluru", "bengaluru": "Bengaluru", "blr": "Bengaluru",
        "gurgaon": "Gurugram", "gurugram": "Gurugram",
        "bombay": "Mumbai", "mumbai": "Mumbai",
        "hydrabad": "Hyderabad", "hyderabad": "Hyderabad",
    }
    df["_city"] = df[city_col].astype("string").str.strip().str.lower().map(city_map).fillna(df[city_col].astype("string").str.strip().str.title())
else:
    df["_city"] = "Unknown"

if test_col:
    test_mask = df[test_col].astype("string").str.strip().str.lower().isin(["true", "1", "yes", "y"])
else:
    test_mask = pd.Series(False, index=df.index)
test_count = int(test_mask.sum())

if status_col:
    delivered_mask = df[status_col].astype("string").str.lower().str.contains("deliver", na=False)
elif delivered_at_col:
    delivered_mask = df[delivered_at_col].notna()
else:
    # If no status/delivered timestamp exists, retain rows but disclose the limitation.
    delivered_mask = pd.Series(True, index=df.index)
    st.warning("No delivery status or delivered timestamp column was found. The dashboard is using all non-test, non-negative-GMV rows; delivered-order metrics may be overstated.")

base = df.loc[delivered_mask & ~test_mask & (df["_gmv"] >= 0)].copy()
base["_net_gmv"] = base["_gmv"] - base["_refund"]
base["_net_revenue"] = base["_gmv"] - base["_discount"] - base["_refund"]

if promised_col and delivered_minutes_col:
    promised = pd.to_numeric(base[promised_col], errors="coerce")
    actual = pd.to_numeric(base[delivered_minutes_col], errors="coerce")
    base["_on_time"] = actual.le(promised)
elif promised_col and delivered_at_col:
    delivered_ist = parse_mixed_ist(base[delivered_at_col])
    actual = (delivered_ist - base["_placed_ist"]).dt.total_seconds() / 60
    base["_on_time"] = actual.le(pd.to_numeric(base[promised_col], errors="coerce"))
else:
    base["_on_time"] = np.nan

all_cleaned = base.copy()
since = base[base["_since_launch"]].copy()

# Optional experiment and rider-cost inputs.
experiment, experiment_path = read_optional_csv(["experiment", "assignment"], ["experiment_assignment.csv"])
rider_cost, rider_cost_path = read_optional_csv(["cost rider", "rider cost", "cost by hour"], ["cost_rider_by_hour.csv"])
cost_json_path = locate_data_file(["cost sheet"], ["cost_sheet.json"])

# Filters
st.sidebar.header("Dashboard filters")
city_options = sorted(since["_city"].dropna().unique().tolist())
period_options = ["Night", "Day"]
week_options = sorted(since["_week"].dropna().unique().tolist())
selected_cities = st.sidebar.multiselect("City", city_options, default=city_options)
selected_periods = st.sidebar.multiselect("Hour band", period_options, default=period_options)
selected_weeks = st.sidebar.multiselect("Week", week_options, default=week_options)
f = since[since["_city"].isin(selected_cities) & since["_period"].isin(selected_periods) & since["_week"].isin(selected_weeks)].copy()

# Executive summary
st.subheader("Executive overview — since launch")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Delivered orders", f"{len(f):,}")
c2.metric("Gross GMV", f"₹{f['_gmv'].sum():,.0f}")
c3.metric("Average order value", f"₹{f['_gmv'].mean():,.2f}" if len(f) else "—")
c4.metric("On-time delivery", f"{f['_on_time'].mean()*100:.1f}%" if f["_on_time"].notna().any() else "Not available")

night_share = (since["_period"].eq("Night").mean() * 100) if len(since) else 0
st.caption(f"Night-order share since launch: {night_share:.2f}% | Raw rows: {raw_count:,} | Cleaned delivered rows across all dates: {len(all_cleaned):,}")

# Navigation without any map section.
tabs = st.tabs(["📊 Overview", "🏙️ City analysis", "💸 Unit economics", "👥 Customer analysis", "🧪 Experiment", "🧹 Data quality", "📋 CFO & AI", "🔎 Data explorer"])

with tabs[0]:
    st.subheader("Night vs Day performance")
    if f.empty:
        st.info("No records match the selected filters.")
    else:
        summary = f.groupby("_period", as_index=False).agg(
            orders=(gmv_col, "size"), gmv=("_gmv", "sum"), net_gmv=("_net_gmv", "sum"),
            aov=("_gmv", "mean"), on_time_pct=("_on_time", "mean"),
            refund_rate=("_refund", "sum")
        )
        summary["on_time_pct"] *= 100
        summary["refund_rate"] = np.where(summary["gmv"] != 0, summary["refund_rate"] / summary["gmv"] * 100, np.nan)
        st.dataframe(summary.round(2), use_container_width=True, hide_index=True)
        left, right = st.columns(2)
        with left:
            st.plotly_chart(px.bar(summary, x="_period", y="orders", color="_period", title="Delivered orders: Night vs Day", template="plotly_white"), use_container_width=True)
        with right:
            st.plotly_chart(px.bar(summary, x="_period", y="aov", color="_period", title="Average order value (₹)", template="plotly_white"), use_container_width=True)
        weekly = f.groupby(["_week", "_period"], as_index=False).size()
        st.plotly_chart(px.line(weekly, x="_week", y="size", color="_period", markers=True, title="Weekly order trend", template="plotly_white"), use_container_width=True)

with tabs[1]:
    st.subheader("City performance")
    city = f.groupby("_city", as_index=False).agg(orders=(gmv_col, "size"), gmv=("_gmv", "sum"), net_gmv=("_net_gmv", "sum"), aov=("_gmv", "mean"))
    city = city.sort_values("net_gmv", ascending=False)
    st.dataframe(city.round(2), use_container_width=True, hide_index=True)
    if not city.empty:
        st.plotly_chart(px.bar(city, x="_city", y="net_gmv", title="Net GMV by city (₹)", template="plotly_white"), use_container_width=True)
        night_city = f[f["_period"] == "Night"].groupby("_city", as_index=False).agg(night_orders=(gmv_col, "size"), night_gmv=("_gmv", "sum"))
        st.plotly_chart(px.bar(night_city, x="_city", y="night_orders", title="Night orders by city", template="plotly_white"), use_container_width=True)

with tabs[2]:
    st.subheader("Contribution margin / unit economics")
    st.info("Margin is shown only when all required cost components can be mapped safely. The app will not invent rider, packaging, or store-night costs.")
    if rider_cost is None:
        st.warning("Rider cost file not found. Add Dataset/cost_rider_by_hour.csv to calculate margin.")
    else:
        st.write("Rider-cost file detected:", str(rider_cost_path.name))
        st.dataframe(rider_cost.head(20), use_container_width=True, hide_index=True)
    st.write("Available order-level revenue fields:")
    st.dataframe(pd.DataFrame({"Metric": ["GMV", "Discount", "Refund"], "Source column": [gmv_col, discount_col or "Not found", refund_col or "Not found"]}), hide_index=True, use_container_width=True)
    st.warning("Do not use the contribution margin as a final CFO result until rider cost by hour, packaging cost, and fixed store-night cost (including zero-order nights) are reconciled to the supplied cost sheet.")

with tabs[3]:
    st.subheader("Customer behaviour")
    if customer_col is None:
        st.warning("Customer ID column not found. Add a customer_id/user_id field to calculate repeat rates.")
    else:
        night = since[since["_period"] == "Night"]
        counts = night.groupby(customer_col).size()
        repeat_rate = (counts.ge(2).mean() * 100) if len(counts) else np.nan
        a, b, c = st.columns(3)
        a.metric("Night customers", f"{len(counts):,}")
        b.metric("Night repeat rate", f"{repeat_rate:.2f}%" if pd.notna(repeat_rate) else "—")
        c.metric("Customers with 2+ night orders", f"{int(counts.ge(2).sum()):,}")
        st.plotly_chart(px.histogram(counts.reset_index(name="night_orders"), x="night_orders", nbins=20, title="Night orders per night customer", template="plotly_white"), use_container_width=True)

with tabs[4]:
    st.subheader("Free-delivery experiment")
    if experiment is None:
        st.warning("Experiment assignment file not found. Add Dataset/experiment_assignment.csv.")
    elif customer_col is None:
        st.warning("Cannot join experiment assignments because customer ID is missing in orders.")
    else:
        exp_customer = find_col(experiment, ["customer_id", "customerid", "user_id", "userid"], False, "experiment customer ID")
        group_col = find_col(experiment, ["experiment_group", "group", "variant", "treatment_group", "assignment"], False, "experiment group")
        if exp_customer is None or group_col is None:
            st.error(f"Could not map experiment columns. Available: {list(experiment.columns)}")
        else:
            night_orders = since[since["_period"] == "Night"].groupby(customer_col).size().rename("night_orders").reset_index()
            exp = experiment[[exp_customer, group_col]].drop_duplicates().merge(night_orders, left_on=exp_customer, right_on=customer_col, how="left")
            exp["night_orders"] = exp["night_orders"].fillna(0)
            result = exp.groupby(group_col, as_index=False).agg(assigned_users=(exp_customer, "nunique"), total_night_orders=("night_orders", "sum"), avg_night_orders_per_user=("night_orders", "mean"))
            st.dataframe(result.round(4), use_container_width=True, hide_index=True)
            if len(result) == 2:
                control = result.iloc[0]
                treated = result.iloc[1]
                st.caption("Lift is computed as the second displayed group relative to the first; verify which group is control/free-delivery from the labels before reporting.")
                if control["avg_night_orders_per_user"] != 0:
                    lift = (treated["avg_night_orders_per_user"] / control["avg_night_orders_per_user"] - 1) * 100
                    st.metric("Difference between displayed groups", f"{lift:+.2f}%")
            st.plotly_chart(px.bar(result, x=group_col, y="avg_night_orders_per_user", title="Night orders per assigned user", template="plotly_white"), use_container_width=True)
            st.warning("This dashboard view is descriptive. Randomisation balance, confidence intervals, significance, AOV/margin effects and novelty-by-week should be validated in the analysis notebook before submission.")

with tabs[5]:
    st.subheader("Data quality checks")
    quality = pd.DataFrame([
        ["Raw order rows", raw_count],
        ["Duplicate rows removed", duplicate_count],
        ["Rows with invalid/unparsed timestamps", invalid_timestamp_count],
        ["Rows with negative GMV (refund review)", negative_gmv_count],
        ["Test rows excluded", test_count],
        ["Cleaned delivered orders (all dates)", len(all_cleaned)],
        ["Cleaned delivered orders since launch", len(since)],
        ["Explicit UTC timestamp rows (Z/offset)", int(raw[date_col].astype("string").str.contains(r"(Z|[+-]\d{2}:?\d{2})$", case=False, regex=True, na=False).sum())],
    ], columns=["Check", "Rows"])
    st.dataframe(quality, use_container_width=True, hide_index=True)
    st.caption(f"Timestamp source column detected: {date_col}. Naive timestamps are interpreted as IST; timezone-marked values are converted to IST.")
    if city_col:
        st.write("Standardized city counts")
        st.dataframe(df["_city"].value_counts().rename_axis("City").reset_index(name="Rows"), use_container_width=True, hide_index=True)

with tabs[6]:
    st.subheader("CFO decision & AI judgment")
    st.markdown("""
**Decision discipline:** Do not scale or shut down night delivery based on GMV or order growth alone. The decision should depend on fully loaded contribution margin per order, incremental customer behaviour, and experiment uncertainty.

**Evidence to include in the final CFO memo:**
1. Night vs day contribution margin after discounts, rider cost, packaging and allocated store-night cost.
2. Randomized free-delivery experiment effect with confidence intervals and a clear treatment/control definition.
3. Night repeat rate and whether night users also increase daytime orders.

**Risks:** timezone misclassification around midnight, refunds represented as negative rows, city spelling variants, fixed store costs on zero-order nights, and novelty effects.

**AI judgment:** AI can assist with schema discovery, code drafting and anomaly checks. Validate every metric against independent SQL/Python queries; do not accept generated calculations without reconciling row counts and definitions.
""")
    for filename, title in [("CFO_memo.md", "CFO memo"), ("AI_judgment.md", "AI judgment"), ("README_report.md", "Full report")]:
        p = ROOT / "docs" / filename
        if p.exists():
            with st.expander(f"Read {title}"):
                st.markdown(p.read_text(encoding="utf-8"))

with tabs[7]:
    st.subheader("Filtered order explorer")
    show_cols = [c for c in [order_col, customer_col, city_col, date_col, status_col, gmv_col, discount_col, refund_col, promised_col, delivered_minutes_col] if c and c in f.columns]
    show = f[show_cols + ["_period", "_week", "_net_gmv"]].copy()
    st.dataframe(show.head(1000), use_container_width=True, hide_index=True)
    st.download_button("Download filtered orders CSV", show.to_csv(index=False).encode("utf-8"), "zippto_filtered_orders.csv", "text/csv")

st.divider()
st.caption("Zippto Night Owl Analytics | Map removed | Verify cost allocation and experiment inference before final submission.")
