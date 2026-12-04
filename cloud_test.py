
import streamlit as st
import runpy
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent

st.title("SENSE-X Startup Diagnostics")

st.success("Diagnostic application started.")

if st.button("Launch SENSE-X"):

    st.info("Starting main SENSE-X application...")

    try:
        runpy.run_path(
            str(ROOT / "sensex_app.py"),
            run_name="__main__"
        )

        st.success("Main application execution completed.")

    except Exception:
        st.error("SENSE-X startup failed.")
        st.code(traceback.format_exc())
