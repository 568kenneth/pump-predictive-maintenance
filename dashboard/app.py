"""
Predictive Maintenance Dashboard
Run with:  streamlit run dashboard/app.py
"""
import sqlite3
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "processed" / "pump_features.csv"
MODEL_DIR = ROOT / "models"
DB_PATH = ROOT / "db" / "pump_pdm.db"

st.set_page_config(page_title="Pump Predictive Maintenance", layout="wide")


@st.cache_data
def load_data():
    df = pd.read_csv(FEATURES, parse_dates=["timestamp"])
    return df


@st.cache_resource
def load_model():
    best_name = (MODEL_DIR / "best_model.txt").read_text().strip()
    model = joblib.load(MODEL_DIR / f"{best_name}.joblib")
    feature_cols = joblib.load(MODEL_DIR / "feature_cols.joblib")
    scaler = joblib.load(MODEL_DIR / "scaler.joblib") if best_name == "logistic_regression" else None
    return model, feature_cols, scaler, best_name


@st.cache_data
def load_db_tables():
    conn = sqlite3.connect(DB_PATH)
    assets = pd.read_sql("SELECT * FROM assets", conn)
    history = pd.read_sql("SELECT * FROM maintenance_history ORDER BY maintenance_date DESC", conn)
    conn.close()
    return assets, history


def predict_failure_proba(model, scaler, feature_cols, row_df):
    X = row_df[feature_cols]
    if scaler is not None:
        X = scaler.transform(X)
    return model.predict_proba(X)[:, 1]


df = load_data()
model, feature_cols, scaler, best_name = load_model()
assets_tbl, history_tbl = load_db_tables()

# ---------------- Replay control ----------------
# The sensor stream is pre-recorded, so a slider lets a viewer move back in time and see how the
# risk score built up before a failure. The hour can also be set in the link, e.g. ?hour=3650.
first_time, last_time = df["timestamp"].min(), df["timestamp"].max()
total_hours = int((last_time - first_time).total_seconds() // 3600)
requested_hour = int(st.query_params.get("hour", total_hours))
replay_hour = st.sidebar.slider(
    "Replay time (hours since start)", 200, total_hours, min(max(requested_hour, 200), total_hours)
)
df = df[df["timestamp"] <= first_time + pd.Timedelta(hours=replay_hour)]

st.title("🔧 AI-Based Predictive Maintenance — Industrial Pumps")
st.caption(
    f"Serving model: **{best_name}** · Data: SIMULATED pump sensor stream (demo only) · "
    "Locations and maintenance history are invented placeholders · "
    "Only 3 of the 12 pumps were held out from training, so scores on the others are optimistic"
)

# ---------------- Sidebar: asset list ----------------
st.sidebar.header("Asset list")
asset_ids = sorted(df["asset_id"].unique())
selected_asset = st.sidebar.selectbox("Select pump", asset_ids)

latest_by_asset = df.sort_values("timestamp").groupby("asset_id").tail(1).copy()
latest_by_asset["failure_probability"] = predict_failure_proba(
    model, scaler, feature_cols, latest_by_asset
)

for _, r in latest_by_asset.sort_values("failure_probability", ascending=False).iterrows():
    risk = "🔴" if r["failure_probability"] > 0.5 else ("🟠" if r["failure_probability"] > 0.2 else "🟢")
    st.sidebar.write(f"{risk} **{r['asset_id']}** — {r['failure_probability']:.0%} risk")

# ---------------- Top row: health score + failure probability ----------------
asset_df = df[df["asset_id"] == selected_asset].sort_values("timestamp")
latest = asset_df.tail(1).copy()
latest["failure_probability"] = predict_failure_proba(model, scaler, feature_cols, latest)
latest_row = latest.iloc[0]

info = assets_tbl[assets_tbl["asset_id"] == selected_asset].iloc[0]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Health score", f"{latest_row['health_score']:.0f} / 100")
col2.metric("Failure probability", f"{latest_row['failure_probability']:.1%}")
col3.metric("Operating hours", f"{latest_row['operating_hours']:.0f}")
col4.metric("Location", info["location"])

# ---------------- Maintenance alerts ----------------
st.subheader("⚠️ Maintenance alerts")
alerts = latest_by_asset[latest_by_asset["failure_probability"] > 0.2].sort_values(
    "failure_probability", ascending=False
)
if alerts.empty:
    st.success("No pumps currently exceed the risk threshold.")
else:
    for _, r in alerts.iterrows():
        level = "🔴 HIGH" if r["failure_probability"] > 0.5 else "🟠 MEDIUM"
        st.warning(
            f"{level} — **{r['asset_id']}**: {r['failure_probability']:.0%} failure probability, "
            f"health score {r['health_score']:.0f}/100. Recommend inspection."
        )

# ---------------- Sensor trends ----------------
st.subheader(f"📈 Sensor trends — {selected_asset}")
trend_window = asset_df.tail(500)
sensor_choice = st.multiselect(
    "Sensors to plot",
    ["temperature", "pressure", "flow_rate", "vibration", "motor_current", "rpm"],
    default=["vibration", "temperature", "flow_rate"],
)
if sensor_choice:
    fig = go.Figure()
    for s in sensor_choice:
        fig.add_trace(go.Scatter(x=trend_window["timestamp"], y=trend_window[s], name=s, mode="lines"))
    at_risk = trend_window[trend_window["failure"] == 1]
    if not at_risk.empty:
        fig.add_vrect(
            x0=at_risk["timestamp"].min(), x1=at_risk["timestamp"].max(),
            fillcolor="red", opacity=0.1, line_width=0,
        )
    fig.update_layout(height=420, legend=dict(orientation="h"))
    st.plotly_chart(fig, width="stretch")

# ---------------- Health score history ----------------
st.subheader("🩺 Health score history")
fig2 = px.line(trend_window, x="timestamp", y="health_score")
fig2.add_hline(y=60, line_dash="dash", line_color="orange", annotation_text="Watch threshold")
fig2.add_hline(y=30, line_dash="dash", line_color="red", annotation_text="Critical threshold")
st.plotly_chart(fig2, width="stretch")

# ---------------- Asset list table + maintenance history ----------------
c1, c2 = st.columns([1, 1])
with c1:
    st.subheader("📋 Asset list")
    display = latest_by_asset[["asset_id", "health_score", "failure_probability", "operating_hours"]].copy()
    display = display.merge(assets_tbl[["asset_id", "location", "pump_type"]], on="asset_id")
    display["failure_probability"] = (display["failure_probability"] * 100).round(1)
    st.dataframe(display.sort_values("failure_probability", ascending=False), width="stretch", hide_index=True)

with c2:
    st.subheader(f"🛠️ Maintenance history — {selected_asset}")
    hist = history_tbl[history_tbl["asset_id"] == selected_asset]
    st.dataframe(hist[["maintenance_date", "maintenance_type", "notes"]], width="stretch", hide_index=True)
