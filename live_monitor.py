
# ==========================================
# PROJECT: SENSE-X
# STEP 12: REAL-TIME MACHINE MONITORING
# ==========================================

import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import joblib
import plotly.express as px
import time
from explainable_ai import explain_prediction
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Sensor names
FEATURES = [
    "temperature",
    "vibration",
    "rpm",
    "sound",
    "power"
]

# 1. Autoencoder architecture
class Autoencoder(nn.Module):

    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(5, 8),
            nn.ReLU(),
            nn.Linear(8, 3),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.Linear(3, 8),
            nn.ReLU(),
            nn.Linear(8, 5)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


# 2. Load trained AI models
@st.cache_resource
def load_models():

    isolation = joblib.load(
        ROOT / "sensex_model.pkl"
    )

    scaler = joblib.load(
        ROOT / "sensex_scaler.pkl"
    )

    threshold = joblib.load(
        ROOT / "sensex_threshold.pkl"
    )

    autoencoder = Autoencoder()

    autoencoder.load_state_dict(
        torch.load(
            ROOT / "sensex_autoencoder.pth",
            map_location="cpu",
            weights_only=True
        )
    )

    autoencoder.eval()

    return isolation, scaler, autoencoder, threshold



# 3. Generate live sensor readings
def generate_reading(mode):

    temperature = np.random.normal(45, 1)
    vibration = np.random.normal(2, 0.15)
    rpm = np.random.normal(1500, 10)
    sound = np.random.normal(40, 2)
    power = np.random.normal(2.5, 0.08)

    if mode == "Overheating":
        temperature += 20
        power += 0.4

    elif mode == "Vibration Fault":
        vibration += 3
        sound += 15
        rpm -= 100

    elif mode == "Critical Fault":
        temperature += 35
        vibration += 6
        rpm -= 300
        sound += 35
        power += 1.5

    return pd.DataFrame([[
        temperature,
        vibration,
        rpm,
        sound,
        power
    ]], columns=FEATURES)


# 4. Make live AI predictions
def predict_reading(reading, isolation, scaler, autoencoder, threshold):

    isolation_prediction = int(
        isolation.predict(reading)[0] == -1
    )

    scaled = scaler.transform(reading.values)

    tensor = torch.tensor(
        scaled,
        dtype=torch.float32
    )

    with torch.no_grad():

        reconstructed = autoencoder(tensor)

        error = torch.mean(
            (tensor - reconstructed) ** 2
        ).item()

    autoencoder_prediction = int(
        error > threshold
    )

    score = (
        isolation_prediction
        + autoencoder_prediction
    )

    status = {
        0: "NORMAL",
        1: "WATCH",
        2: "HIGH ALERT"
    }[score]

    return (
        isolation_prediction,
        autoencoder_prediction,
        error,
        status
    )


def render_live_monitor():
    isolation, scaler, autoencoder, threshold = load_models()

    # 5. Initialize session memory
    if "history" not in st.session_state:
        st.session_state.history = []

    if "counter" not in st.session_state:
        st.session_state.counter = 0

    # 6. Dashboard heading
    st.header("Live AI Monitor")

    st.subheader(
        "Real-Time Hybrid AI Machine Monitoring"
    )

    st.caption(
        "Virtual machine simulation with live AI inference"
    )

    # 7. Sidebar controls
    st.sidebar.header("Machine Controls")

    mode = st.sidebar.selectbox(
        "Machine Operating Mode",
        [
            "Normal",
            "Overheating",
            "Vibration Fault",
            "Critical Fault"
        ]
    )

    selected_sensor = st.sidebar.selectbox(
        "Select Sensor Graph",
        FEATURES
    )

    running = st.sidebar.toggle(
        "Start Live Monitoring",
        value=False
    )

    delay = st.sidebar.slider(
        "Refresh Interval (seconds)",
        min_value=1,
        max_value=5,
        value=1
    )

    if st.sidebar.button("Reset Monitoring"):

        st.session_state.history = []
        st.session_state.counter = 0

    # 8. Generate and analyze new reading
    if running:

        reading = generate_reading(mode)

        iso, ae, error, status = predict_reading(
            reading, isolation, scaler, autoencoder, threshold
        )

        st.session_state.counter += 1

        record = reading.iloc[0].to_dict()

        record["time"] = st.session_state.counter
        record["isolation_anomaly"] = iso
        record["autoencoder_anomaly"] = ae
        record["reconstruction_error"] = error
        record["hybrid_status"] = status
        record["simulated_mode"] = mode

        st.session_state.history.append(record)

        # Keep latest 200 readings
        st.session_state.history = (
            st.session_state.history[-200:]
        )

    # 9. Display live results
    if st.session_state.history:

        df = pd.DataFrame(
            st.session_state.history
        )

        latest = df.iloc[-1]

        st.subheader("Live Sensor Readings")

        c1, c2, c3, c4, c5 = st.columns(5)

        c1.metric(
            "Temperature",
            f"{latest['temperature']:.2f} °C"
        )

        c2.metric(
            "Vibration",
            f"{latest['vibration']:.2f} mm/s"
        )

        c3.metric(
            "Motor Speed",
            f"{latest['rpm']:.0f} RPM"
        )

        c4.metric(
            "Sound",
            f"{latest['sound']:.2f} dB"
        )

        c5.metric(
            "Power",
            f"{latest['power']:.2f} kW"
        )

        st.divider()

        # 10. Persistent early warning
        recent = df.tail(20)

        high_alert_count = int(
            (recent["hybrid_status"] == "HIGH ALERT").sum()
        )

        final_status = latest["hybrid_status"]

        if len(recent) == 20 and high_alert_count >= 5:
            final_status = "CRITICAL WARNING"

        st.subheader("AI Machine Status")

        if final_status == "CRITICAL WARNING":
            st.error("🚨 CRITICAL WARNING")

        elif final_status == "HIGH ALERT":
            st.error("⚠️ HIGH ALERT")

        elif final_status == "WATCH":
            st.warning("👀 WATCH")

        else:
            st.success("✅ NORMAL")

        # 11. Model predictions
        a, b, c = st.columns(3)

        a.metric(
            "Isolation Forest",
            "ANOMALY" if latest["isolation_anomaly"]
            else "NORMAL"
        )

        b.metric(
            "Autoencoder",
            "ANOMALY" if latest["autoencoder_anomaly"]
            else "NORMAL"
        )

        c.metric(
            "Reconstruction Error",
            f"{latest['reconstruction_error']:.4f}"
        )

        st.caption(
            f"Autoencoder threshold: {threshold:.4f}"
        )

        st.write(
            "High alerts in latest 20 readings:",
            high_alert_count
        )

        st.divider()

        # EXPLAINABLE AI SECTION

        st.divider()

        st.subheader("Explainable AI - Why This Alert?")

        latest_reading = df[FEATURES].tail(1)

        explanation, dominant_sensor, recommendation = (
            explain_prediction(
                latest_reading,
                scaler,
                autoencoder
            )
        )

        if latest["autoencoder_anomaly"] == 1:

            st.warning(
                "Primary contributing sensor: "
                + dominant_sensor.upper()
            )

            st.write(
                "The Autoencoder found its largest "
                "reconstruction error in the "
                + dominant_sensor
                + " sensor."
            )

            st.info(
                "Suggested inspection: "
                + recommendation
            )

        elif latest["isolation_anomaly"] == 1:

            st.warning(
                "Isolation Forest detected an anomaly. "
                "The Autoencoder did not exceed "
                "its anomaly threshold."
            )

        else:

            st.success(
                "Neither AI model flagged "
                "the latest reading."
            )

        # Sensor contribution chart
        explanation_chart = px.bar(

            explanation,

            x="Contribution (%)",

            y="Sensor",

            orientation="h",

            color="Reconstruction Error",

            color_continuous_scale="YlOrRd",

            title="Sensor Contribution to Reconstruction Error"

        )

        explanation_chart.update_layout(

            yaxis={
                "categoryorder": "total ascending"
            },

            xaxis_range=[0, 100]

        )

        st.plotly_chart(
            explanation_chart,
            use_container_width=True
        )

        # Detailed explanation table
        st.dataframe(

            explanation.round(4),

            use_container_width=True

        )

        st.caption(
            "Contributions explain the Autoencoder's "
            "reconstruction error, not confirmed "
            "physical root causes."
        )

        st.divider()


        # 12. Live sensor graph
        st.subheader("Live Sensor Graph")

        fig = px.line(
            df,
            x="time",
            y=selected_sensor,
            title=selected_sensor.upper() + " - Live",
            markers=True
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # 13. Recent readings
        st.subheader("Recent Machine Readings")

        st.dataframe(
            df.tail(10),
            use_container_width=True
        )

    else:

        st.info(
            "Turn on Start Live Monitoring "
            "in the sidebar to begin."
        )

    # 14. Automatically refresh dashboard
    if running:

        time.sleep(delay)

        st.rerun()


if __name__ == "__main__":
    st.set_page_config(
        page_title="SENSE-X Live Monitor",
        page_icon="⚙️",
        layout="wide"
    )
    render_live_monitor()
