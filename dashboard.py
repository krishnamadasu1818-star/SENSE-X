
# =================================================
# PROJECT: SENSE-X
# STEP 10: HYBRID AI DASHBOARD INTEGRATION
# =================================================

import streamlit as st
import pandas as pd
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="SENSE-X Hybrid AI Dashboard",
    page_icon="⚙️",
    layout="wide"
)

# Load hybrid results
@st.cache_data
def load_data():
    return pd.read_csv("data/hybrid_results.csv")

df = load_data()

# Dashboard heading
st.title("⚙️ SENSE-X")
st.subheader("Hybrid AI-Based Predictive Machine Monitoring")

st.markdown(
    "An intelligent machine monitoring system "
    "using Machine Learning and Deep Learning."
)

st.divider()

# Sidebar
st.sidebar.title("Dashboard Controls")

selected_sensor = st.sidebar.selectbox(
    "Select Sensor",
    [
        "temperature",
        "vibration",
        "rpm",
        "sound",
        "power"
    ]
)

# Calculate metrics
total_readings = len(df)

isolation_count = int(
    df["isolation_anomaly"].sum()
)

autoencoder_count = int(
    df["autoencoder_anomaly"].sum()
)

hybrid_alerts = int(
    (df["hybrid_status"] != "NORMAL").sum()
)

critical_alerts = int(
    (df["final_status"] == "CRITICAL WARNING").sum()
)

# Metric cards
st.subheader("AI System Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Readings",
    total_readings
)

col2.metric(
    "Isolation Forest Anomalies",
    isolation_count
)

col3.metric(
    "Autoencoder Anomalies",
    autoencoder_count
)

col4.metric(
    "Hybrid Alerts",
    hybrid_alerts
)

st.divider()

# Current machine status
st.subheader("Current Machine Health")

latest = df.iloc[-1]

if latest["final_status"] == "CRITICAL WARNING":

    st.error(
        "🚨 CRITICAL WARNING: "
        "Persistent agreement between both AI models detected."
    )

elif latest["final_status"] == "HIGH ALERT":

    st.warning(
        "⚠️ HIGH ALERT: Both AI models detected an anomaly."
    )

elif latest["final_status"] == "WATCH":

    st.warning(
        "👀 WATCH: One AI model detected an unusual reading."
    )

else:

    st.success(
        "✅ NORMAL: Latest reading is classified as normal."
    )

st.write(
    "Latest reading number:",
    int(latest["time"])
)

st.divider()

# Sensor monitoring
st.subheader("Machine Sensor Monitoring")

fig = px.line(
    df,
    x="time",
    y=selected_sensor,
    title=selected_sensor.upper() + " Monitoring",
    labels={
        "time": "Reading Number",
        selected_sensor: selected_sensor.capitalize()
    }
)

fig.add_vline(
    x=2200,
    line_dash="dash",
    line_color="orange",
    annotation_text="Degradation starts"
)

fig.add_vrect(
    x0=2700,
    x1=2750,
    fillcolor="red",
    opacity=0.15,
    line_width=0,
    annotation_text="Simulated fault"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.divider()

# Model comparison
st.subheader("AI Model Comparison")

comparison = pd.DataFrame({
    "AI Model": [
        "Isolation Forest",
        "Autoencoder"
    ],
    "Detected Anomalies": [
        isolation_count,
        autoencoder_count
    ]
})

bar_chart = px.bar(
    comparison,
    x="AI Model",
    y="Detected Anomalies",
    title="Anomaly Detection Comparison",
    text="Detected Anomalies"
)

st.plotly_chart(
    bar_chart,
    use_container_width=True
)

st.divider()

# Hybrid status distribution
st.subheader("Hybrid AI Status Distribution")

status_counts = (
    df["hybrid_status"]
    .value_counts()
    .reset_index()
)

status_counts.columns = [
    "Status",
    "Count"
]

pie_chart = px.pie(
    status_counts,
    names="Status",
    values="Count",
    title="Normal, Watch and High Alert Distribution"
)

st.plotly_chart(
    pie_chart,
    use_container_width=True
)

st.divider()

# Alert records
st.subheader("Hybrid AI Alert Records")

alerts = df[
    df["final_status"] != "NORMAL"
]

if not alerts.empty:

    st.dataframe(
        alerts[
            [
                "time",
                "temperature",
                "vibration",
                "rpm",
                "sound",
                "power",
                "isolation_anomaly",
                "autoencoder_anomaly",
                "hybrid_status",
                "final_status"
            ]
        ].tail(30),
        use_container_width=True
    )

else:

    st.info("No hybrid alerts detected.")

st.divider()

# Critical warning summary
st.subheader("Critical Warning Summary")

st.metric(
    "Critical Warning Records",
    critical_alerts
)

# Complete dataset
with st.expander("View Complete Hybrid Dataset"):

    st.dataframe(
        df,
        use_container_width=True
    )

# Footer
st.divider()

st.caption(
    "SENSE-X | Hybrid AI Predictive Machine Monitoring | "
    "Academic Project Prototype"
)

