from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title='Zippto Night Owl | Analytics', page_icon='🦉', layout='wide')
ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'outputs' / 'cleaned_delivered_orders.csv'

st.title('🦉 Zippto Night Owl — Late-night Delivery Analytics')
st.caption('Decision dashboard | Night = 00:00–03:59 IST | Launch date = 28 Sep 2026')

@st.cache_data
def load_csv(file):
    return pd.read_csv(file, low_memory=False)

with st.sidebar:
    st.header('Data source')
    uploaded = st.file_uploader('Upload cleaned_delivered_orders.csv', type=['csv'])
    st.caption('Or run src/analyze.py first and place its output in outputs/.')

try:
    df = load_csv(uploaded) if uploaded else load_csv(DEFAULT)
except Exception:
    st.warning('No cleaned dataset found yet. Upload outputs/cleaned_delivered_orders.csv after running the analysis pipeline.')
    st.code('python src/analyze.py --data-dir data/raw --output-dir outputs')
    st.stop()

required = ['_city','_placed_ist','_gmv','_is_night','_since_launch']
missing = [c for c in required if c not in df.columns]
if missing:
    st.error(f'CSV is missing expected pipeline columns: {missing}')
    st.stop()

df['_placed_ist'] = pd.to_datetime(df['_placed_ist'], errors='coerce')
df = df.dropna(subset=['_placed_ist']).copy()
df['_week'] = df['_placed_ist'].dt.strftime('%G-W%V')
df['_hour_band'] = df['_placed_ist'].dt.hour.map(lambda h: '00–03 Night' if h < 4 else '04–05' if h < 6 else '06–23')
if '_contribution' not in df: df['_contribution'] = float('nan')
if '_on_time' not in df: df['_on_time'] = float('nan')
if '_refund' not in df: df['_refund'] = 0.0
if '_net_gmv' not in df: df['_net_gmv'] = df['_gmv'] - df['_refund']
if '_customer_id' not in df:
    candidates = [c for c in df.columns if c.lower() in ('customer_id','user_id')]
    df['_customer_id'] = df[candidates[0]] if candidates else 'unknown'

with st.sidebar:
    st.header('Filters')
    cities = sorted(df['_city'].dropna().astype(str).unique())
    city_sel = st.multiselect('City', cities, default=cities)
    bands = sorted(df['_hour_band'].unique())
    band_sel = st.multiselect('Hour band', bands, default=bands)
    weeks = sorted(df['_week'].dropna().unique())
    week_sel = st.multiselect('Week', weeks, default=weeks)
    launch_only = st.checkbox('Since launch only', value=True)
    night_filter = st.selectbox('Order period', ['All','Night only','Day only'])

f = df[df['_city'].astype(str).isin(city_sel) & df['_hour_band'].isin(band_sel) & df['_week'].isin(week_sel)].copy()
if launch_only: f = f[f['_since_launch'].astype(bool)]
if night_filter == 'Night only': f = f[f['_is_night'].astype(bool)]
elif night_filter == 'Day only': f = f[~f['_is_night'].astype(bool)]

n = len(f); gmv = f['_gmv'].sum(); aov = f['_gmv'].mean() if n else 0
margin = f['_contribution'].mean(); ontime = f['_on_time'].mean()*100
repeat = (f[f['_is_night'].astype(bool)].groupby('_customer_id').size().ge(2).mean()*100
          if f['_is_night'].astype(bool).any() else float('nan'))

cols = st.columns(5)
cols[0].metric('Delivered orders', f'{n:,}')
cols[1].metric('GMV', f'₹{gmv:,.0f}')
cols[2].metric('AOV', f'₹{aov:,.2f}')
cols[3].metric('CM / order', 'N/A' if pd.isna(margin) else f'₹{margin:,.2f}')
cols[4].metric('On-time', 'N/A' if pd.isna(ontime) else f'{ontime:.1f}%')

if f.empty:
    st.info('No orders match the selected filters.')
    st.stop()

left, right = st.columns(2)
with left:
    st.subheader('Orders by week')
    weekly = f.groupby(['_week','_hour_band']).size().reset_index(name='orders')
    st.plotly_chart(px.bar(weekly, x='_week', y='orders', color='_hour_band', barmode='stack'), use_container_width=True)
with right:
    st.subheader('City-wise net GMV')
    city = f.groupby('_city', as_index=False)['_net_gmv'].sum().sort_values('_net_gmv', ascending=False)
    st.plotly_chart(px.bar(city, x='_city', y='_net_gmv', labels={'_net_gmv':'Net GMV (₹)'}), use_container_width=True)

left, right = st.columns(2)
with left:
    st.subheader('Contribution margin by hour band and city')
    if f['_contribution'].notna().any():
        cm = f.groupby(['_city','_hour_band'], as_index=False).agg(cm_per_order=('_contribution','mean'), orders=('_contribution','size'))
        st.plotly_chart(px.bar(cm, x='_city', y='cm_per_order', color='_hour_band', barmode='group', hover_data=['orders']), use_container_width=True)
    else: st.warning('Contribution margin unavailable. Validate cost-sheet mapping and rerun pipeline.')
with right:
    st.subheader('Night vs day service and value')
    comp = f.groupby('_is_night').agg(orders=('_gmv','size'), AOV=('_gmv','mean'), on_time=('_on_time','mean')).reset_index()
    comp['_is_night'] = comp['_is_night'].map({True:'Night',False:'Day'})
    st.dataframe(comp.rename(columns={'_is_night':'Period','on_time':'On-time rate'}), use_container_width=True, hide_index=True)

st.subheader('Filtered order-level drill-down')
show = [c for c in ['_order_id','_city','_placed_ist','_gmv','_refund','_discount','_contribution','_is_night','_on_time','_week'] if c in f.columns]
st.dataframe(f[show].head(500), use_container_width=True, hide_index=True)
st.download_button('Download filtered data CSV', f[show].to_csv(index=False).encode('utf-8'), 'zippto_filtered_orders.csv', 'text/csv')
st.caption('All figures depend on the uploaded pipeline output. Do not treat preliminary figures as final until raw data and cost allocations are validated.')
