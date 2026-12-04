import streamlit as st

st.set_page_config(
    page_title="SENSE-X Cloud Test",
    layout="wide"
)

st.title("SENSE-X Cloud Test")

st.success("Streamlit Cloud is working!")

st.write("Cloud deployment test successful.")

if st.button("Test Connection"):
    st.success("Button is working!")