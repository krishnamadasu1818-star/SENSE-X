
# ==================================================
# PROJECT: SENSE-X
# STEP 16: PROFESSIONAL AI COMMAND CENTER
# ==================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="SENSE-X | AI Command Center",
    page_icon="⚙️",
    layout="wide"
)

# --------------------------------------------------
# 2. CUSTOM STYLING
# --------------------------------------------------

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    background-color: #152033;
    border: 1px solid #263449;
    padding: 18px;
    border-radius: 14px;
}

[data-testid="stMetricValue"] {
    color: #38BDF8;
}

h1, h2, h3 {
    letter-spacing: 0.3px;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# 3. LOAD PROJECT DATA
# --------------------------------------------------

def load_csv(path):

    if path.exists():
        return pd.read_csv(path)

    return pd.DataFrame()


df = load_csv(DATA / "hybrid_results.csv")

real_df = load_csv(
    DATA / "real_world/real_detection_results.csv"
)

importance = load_csv(
    DATA / "real_world/feature_importance.csv"
)

warning_report = load_csv(
    DATA / "early_warning_performance.csv"
)

if df.empty:

    st.error("Hybrid results dataset is missing.")

    st.stop()

FEATURES = [
    "temperature",
    "vibration",
    "rpm",
    "sound",
    "power"
]

STATUS_COLORS = {
    "NORMAL": "#22C55E",
    "WATCH": "#FACC15",
    "HIGH ALERT": "#F97316",
    "CRITICAL WARNING": "#EF4444"
}

# --------------------------------------------------
# 4. SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("⚙️ SENSE-X")

st.sidebar.caption(
    "INDUSTRIAL INTELLIGENCE PLATFORM"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Sensor Analytics",
        "Live Monitoring",
        "Explainable AI",
        "Early Warning",
        "Model Performance",
        "Alert Center",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.success("Dashboard Online")

st.sidebar.caption(
    "SENSE-X | Version 2.0"
)

# --------------------------------------------------
# 5. MAIN HEADER
# --------------------------------------------------

st.title("⚙️ SENSE-X")

st.caption(
    "HYBRID AI • PREDICTIVE MONITORING • "
    "EXPLAINABLE INTELLIGENCE"
)

st.divider()

# --------------------------------------------------
# 6. OVERVIEW PAGE
# --------------------------------------------------

if page == "Overview":

    st.header("AI Command Center")

    total = len(df)

    alerts = int(
        (df["final_status"] != "NORMAL").sum()
    )

    critical = int(
        (df["final_status"]
         == "CRITICAL WARNING").sum()
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Readings", total)

    c2.metric("AI Algorithms", 3)

    c3.metric("Alert Readings", alerts)

    c4.metric("Critical Readings", critical)

    st.divider()

    latest = df.iloc[-1]

    status = latest["final_status"]

    st.subheader("Latest Recorded Machine Status")

    if status == "NORMAL":

        st.success("NORMAL")

    elif status == "WATCH":

        st.warning("WATCH")

    else:

        st.error(status)

    # Heuristic machine health index

    severity = {
        "NORMAL": 0,
        "WATCH": 1,
        "HIGH ALERT": 2,
        "CRITICAL WARNING": 3
    }

    recent = df.tail(20)

    risk = recent["final_status"].map(
        severity
    ).mean()

    health = float(
        np.clip(100 * (1 - risk / 3), 0, 100)
    )

    left, right = st.columns(2)

    with left:

        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=health,
                title={
                    "text": "Recent Health Index"
                },
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#38BDF8"},
                    "steps": [
                        {
                            "range": [0, 40],
                            "color": "#7F1D1D"
                        },
                        {
                            "range": [40, 70],
                            "color": "#854D0E"
                        },
                        {
                            "range": [70, 100],
                            "color": "#14532D"
                        }
                    ]
                }
            )
        )

        gauge.update_layout(
            template="plotly_dark",
            height=320
        )

        st.plotly_chart(
            gauge,
            use_container_width=True
        )

        st.caption(
            "Heuristic index based on the latest "
            "20 recorded alert statuses."
        )

    with right:

        counts = (
            df["final_status"]
            .value_counts()
            .rename_axis("Status")
            .reset_index(name="Count")
        )

        fig = px.pie(
            counts,
            names="Status",
            values="Count",
            hole=0.55,
            color="Status",
            color_discrete_map=STATUS_COLORS,
            title="Machine Status Distribution"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Sensor Overview")

    columns = st.columns(5)

    for col, sensor in zip(columns, FEATURES):

        col.metric(
            sensor.capitalize(),
            f"{latest[sensor]:.2f}"
        )

# --------------------------------------------------
# 7. SENSOR ANALYTICS PAGE
# --------------------------------------------------

elif page == "Sensor Analytics":

    st.header("Machine Sensor Analytics")

    sensor = st.selectbox(
        "Select Sensor",
        FEATURES
    )

    fig = px.line(
        df,
        x="time",
        y=sensor,
        title=sensor.upper() + " MONITORING"
    )

    fig.update_traces(
        line_color="#38BDF8"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Sensor Statistics")

    st.dataframe(
        df[FEATURES].describe().round(3),
        use_container_width=True
    )

    st.subheader("Sensor Correlation Matrix")

    correlation = df[FEATURES].corr()

    heatmap = px.imshow(
        correlation,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1
    )

    st.plotly_chart(
        heatmap,
        use_container_width=True
    )

# --------------------------------------------------
# 8. LIVE MONITORING PAGE
# --------------------------------------------------

elif page == "Live Monitoring":

    st.header("Real-Time Machine Monitoring")

    st.info(
        "The live monitoring engine runs as a "
        "separate Streamlit application."
    )

    st.write(
        "Open a second VS Code terminal and "
        "execute the following command:"
    )

    st.code(
        r".\venv\Scripts\python.exe -m streamlit "
        r"run live_monitor.py --server.port 8502",
        language="powershell"
    )

    st.link_button(
        "Open Live AI Monitor",
        "http://localhost:8502"
    )

    st.subheader("Live Monitoring Features")

    st.write("• Real-time sensor simulation")

    st.write("• Isolation Forest predictions")

    st.write("• Autoencoder predictions")

    st.write("• Sensor-level Explainable AI")

    st.write("• Interactive fault simulation")

# --------------------------------------------------
# 9. EXPLAINABLE AI PAGE
# --------------------------------------------------

elif page == "Explainable AI":

    st.header("Explainable Artificial Intelligence")

    st.write(
        "Understand which features contribute "
        "to the real-world Random Forest model."
    )

    if importance.empty:

        st.warning(
            "Feature importance file not found."
        )

    else:

        sorted_importance = importance.sort_values(
            "Importance",
            ascending=True
        )

        fig = px.bar(
            sorted_importance,
            x="Importance",
            y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale="Blues",
            title="Real-World Model Feature Importance"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        top = importance.sort_values(
            "Importance",
            ascending=False
        ).iloc[0]

        st.info(
            "Most important model feature: "
            + str(top["Feature"])
        )

        st.dataframe(
            importance,
            use_container_width=True
        )

        st.caption(
            "Random Forest feature importance "
            "describes global model behaviour, "
            "not physical root causes."
        )

    st.write(
        "Individual Autoencoder explanations "
        "are available in the Live Monitoring app."
    )

# --------------------------------------------------
# 10. EARLY WARNING PAGE
# --------------------------------------------------

elif page == "Early Warning":

    st.header("Early Warning Intelligence")

    if warning_report.empty:

        st.warning(
            "Early warning performance report "
            "not found."
        )

    else:

        report = warning_report.iloc[0]

        a, b, c = st.columns(3)

        lead = report["lead_time_readings"]

        a.metric(
            "Warning Lead Time",
            "Not detected" if pd.isna(lead)
            else f"{int(lead)} readings"
        )

        b.metric(
            "False Alert Rate",
            f"{report['false_alert_rate_percent']:.2f}%"
        )

        c.metric(
            "False Critical Readings",
            int(report["false_critical_alerts"])
        )

        image_path = (
            DATA / "early_warning_graph.png"
        )

        if image_path.exists():

            st.image(
                str(image_path),
                use_container_width=True
            )

        st.subheader("Performance Report")

        st.dataframe(
            warning_report,
            use_container_width=True
        )

        st.caption(
            "Results are from retrospective "
            "simulated fault analysis."
        )

# --------------------------------------------------
# 11. MODEL PERFORMANCE PAGE
# --------------------------------------------------

elif page == "Model Performance":

    st.header("Real-World AI Model Evaluation")

    if real_df.empty:

        st.warning(
            "Real-world detection results missing."
        )

    else:

        actual = real_df["condition"]

        predicted = real_df["predicted_anomaly"]

        accuracy = accuracy_score(
            actual, predicted
        )

        balanced = balanced_accuracy_score(
            actual, predicted
        )

        precision = precision_score(
            actual, predicted, zero_division=0
        )

        recall = recall_score(
            actual, predicted, zero_division=0
        )

        f1 = f1_score(
            actual, predicted, zero_division=0
        )

        macro_f1 = f1_score(
            actual,
            predicted,
            average="macro",
            zero_division=0
        )

        a, b, c = st.columns(3)

        a.metric(
            "Accuracy",
            f"{accuracy:.2%}"
        )

        b.metric(
            "Balanced Accuracy",
            f"{balanced:.2%}"
        )

        c.metric(
            "Macro F1",
            f"{macro_f1:.2%}"
        )

        d, e, f = st.columns(3)

        d.metric(
            "Precision",
            f"{precision:.2%}"
        )

        e.metric(
            "Recall",
            f"{recall:.2%}"
        )

        f.metric(
            "F1 Score",
            f"{f1:.2%}"
        )

        st.subheader("Confusion Matrix")

        matrix = confusion_matrix(
            actual,
            predicted,
            labels=[0, 1]
        )

        fig = px.imshow(
            matrix,
            text_auto=True,
            x=["Normal", "Abnormal"],
            y=["Normal", "Abnormal"],
            labels={
                "x": "Predicted Condition",
                "y": "Actual Condition"
            },
            color_continuous_scale="Blues"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.warning(
            "The real-world dataset is highly "
            "imbalanced. Random cycle splitting "
            "may overestimate generalization."
        )

# --------------------------------------------------
# 12. ALERT CENTER PAGE
# --------------------------------------------------

elif page == "Alert Center":

    st.header("Intelligent Alert Center")

    selected = st.multiselect(
        "Filter Alert Levels",
        [
            "WATCH",
            "HIGH ALERT",
            "CRITICAL WARNING"
        ],
        default=[
            "WATCH",
            "HIGH ALERT",
            "CRITICAL WARNING"
        ]
    )

    alerts = df[
        df["final_status"].isin(selected)
    ]

    st.metric(
        "Matching Alert Readings",
        len(alerts)
    )

    st.dataframe(
        alerts.sort_values(
            "time",
            ascending=False
        ),
        use_container_width=True
    )

    st.download_button(
        label="Download Alert Report",
        data=alerts.to_csv(index=False),
        file_name="sensex_alert_report.csv",
        mime="text/csv"
    )

# --------------------------------------------------
# 13. ABOUT PROJECT PAGE
# --------------------------------------------------

elif page == "About Project":

    st.header("About SENSE-X")

    st.markdown("""
    ### An AI That Learns When Something
    ### Is About to Go Wrong

    SENSE-X is an intelligent machine monitoring
    research prototype that combines machine
    learning, deep learning and explainable AI.

    ### AI Algorithms

    - Isolation Forest
    - Deep Learning Autoencoder
    - Random Forest Classifier

    ### Technologies

    - Python
    - Pandas
    - NumPy
    - Scikit-learn
    - PyTorch
    - Streamlit
    - Plotly

    ### Project Capabilities

    - Hybrid anomaly detection
    - Real-time simulated monitoring
    - Explainable AI
    - Early-warning performance analysis
    - Industrial sensor data classification
    - Interactive analytics
    - Downloadable alert reports

    ### Dataset

    UCI Condition Monitoring of Hydraulic Systems.

    Creators: Helwig, Pignanelli and Schutze.

    License: CC BY 4.0.

    ### Limitations

    This application is a research and academic
    prototype. Real-world failure forecasting
    and independent machine generalization
    have not yet been established.
    """)

    st.markdown(
        "[Original UCI Dataset]"
        "(https://archive.ics.uci.edu/dataset/447/"
        "condition+monitoring+of+hydraulic+systems)"
    )

# --------------------------------------------------
# 14. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "SENSE-X v2.0 | Intelligent Machine Monitoring "
    "| Machine Learning & Deep Learning"
)
