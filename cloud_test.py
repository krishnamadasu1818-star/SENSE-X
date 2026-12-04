
import streamlit as st
import importlib
from pathlib import Path

st.set_page_config(
    page_title="SENSE-X Diagnostics",
    layout="wide"
)

st.title("SENSE-X Cloud Diagnostics")

st.success("Streamlit is working!")

st.header("1. Library Compatibility")

libraries = [
    "numpy",
    "pandas",
    "plotly",
    "sklearn",
    "joblib",
    "matplotlib",
    "torch"
]

for library in libraries:
    st.write(f"Testing {library}...")

    try:
        module = importlib.import_module(library)
        version = getattr(
            module, "__version__", "Unknown"
        )
        st.success(f"{library}: {version} - OK")

    except Exception as e:
        st.error(f"{library}: {e}")

st.header("2. Project File Verification")

ROOT = Path(__file__).resolve().parent

files = [
    "sensex_app.py",
    "live_monitor.py",
    "explainable_ai.py",
    "sensex_model.pkl",
    "sensex_scaler.pkl",
    "sensex_threshold.pkl",
    "sensex_autoencoder.pth",
    "sensex_real_model.pkl",
    "data/hybrid_results.csv",
    "data/early_warning_performance.csv",
    "data/early_warning_graph.png",
    "data/real_world/real_detection_results.csv",
    "data/real_world/feature_importance.csv"
]

for file in files:
    if (ROOT / file).is_file():
        st.success(f"FOUND: {file}")
    else:
        st.error(f"MISSING: {file}")

st.success("Diagnostic test completed!")
