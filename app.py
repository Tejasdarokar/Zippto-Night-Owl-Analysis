from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats

# ============================================================
# ZIPPTO NIGHT OWL | Power BI-style Streamlit Dashboard
# Map-free, schema-tolerant, no hard-coded database connection.
# ============================================================

st.set_page_config(
    page_title="Zippto | Night Owl BI",
    page_icon="🌙",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIRS = [ROOT / "Dataset", ROOT / "dataset", ROOT / "data", ROOT / "data" / "raw", ROOT]
LAUNCH_DATE = pd.Timestamp("2026-09-28 00:00:00", tz="Asia/Kolkata")
NIGHT_START, NIGHT_END = 0, 4

# ---------- Styling ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family: Inter, sans-serif;}
.stApp {background:#f4f7fb;}
.block-container {max-width:1500px;padding-top:1.25rem;padding-bottom:2.5rem;}
[data-testid="stSidebar"] {background:#101c36;}
[data-testid="stSidebar"] * {color:#f4f7ff !important;}
[data-testid="stMetric"] {background:#fff;border:1px solid #e4eaf3;border-radius:13px;padding:15px 17px;box-shadow:0 2px 8px rgba(20,40,80,.04);}
[data-testid="stMetricLabel"] {color:#65748b;font-weight:600;}
[data-testid="stMetricValue"] {color:#14213d;font-weight:800;}
