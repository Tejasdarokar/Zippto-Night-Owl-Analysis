from pathlib import Path
import json
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="Zippto | Night Owl BI", page_icon="🌙", layout="wide", initial_sidebar_state="expanded")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Dataset"
LAUNCH = pd.Timestamp("2026-09-28", tz="Asia/Kolkata")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@600;700;800&display=swap');
html,body,[class*="css"]{font-family:'DM Sans',sans-serif} .stApp{background:#F3F6FB;color:#17243A}
.block-container{max-width:1500px;padding-top:1.5rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:#101B33} [data-testid="stSidebar"] *{color:#EAF0FA!important}
.hero{background:linear-gradient(115deg,#101B33,#1C3564 60%,#315DCE);padding:28px 32px;border-radius:18px;color:white;margin-bottom:22px;box-shadow:0 10px 30px #1a315322}
.hero h1{font-family:Manrope,sans-serif;font-size:30px;font-weight:800;color:#fff;margin:0}.hero p{color:#D5E2FA;margin:7px 0 0;font-size:13px}
.pill{display:inline-block;background:#ffffff20;border:1px solid #ffffff40;border-radius:20px;padding:5px 11px;font-size:10px;letter-spacing:1px;margin-bottom:12px}
.kpi{background:white;border:1px solid #E4EAF3;border-radius:14px;padding:17px 18px;min-height:112px;box-shadow:0 4px 14px #1c30520a}
.kpi-label{font-size:10px;font-weight:800;color:#75839A;letter-spacing:.8px;text-transform:uppercase}.kpi-value{font-family:Manrope,sans-serif;font-size:25px;font-weight:800;color:#172A4A;margin-top:8px}.kpi-note{font-size:11px;color:#8A97AA;margin-top:5px}
.section{font-family:Manrope,sans-serif;font-size:18px;font-weight:800;color:#1A2B49;margin:18px 0 10px}
div[data-testid="stDataFrame"]{border:1px solid #E4EAF3;border-radius:10px;overflow:hidden}.stTabs [data-baseweb="tab"]{background:#E8EEF8;border-radius:8px 8px 0 0;padding:9px 14px}.stTabs [aria-selected="true"]{background:white!important;color:#2856B6!important}
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner="Loading source data…")
def load_data():
    # sep=None detects comma/semicolon; Python engine handles quoted fields.
    orders = pd.read_csv(DATA / "orders.csv", sep=None, engine="python")
    stores = pd.read_csv(DATA / "stores.csv", sep=None, engine="python")
    experiment = pd.read_csv(DATA / "experiment_assignment.csv", sep=None, engine="python")
    rider = pd.read_csv(DATA / "cost_rider_by_hour.csv", sep=None, engine="python")
    with open(DATA / "cost_sheet.json", encoding="utf-8") as f:
        costs = json.load(f)
    return orders, stores, experiment, rider, costs

try:
