"""QRShield web app. Start with: python -m streamlit run app.py"""

import streamlit as st

st.set_page_config(page_title="QRShield", page_icon=":material/qr_code_scanner:", layout="wide")

st.navigation([
    st.Page("app_pages/scan.py", title="Scan a code", icon=":material/qr_code_scanner:", default=True),
    st.Page("app_pages/results.py", title="Model results", icon=":material/monitoring:"),
    st.Page("app_pages/method.py", title="How it works", icon=":material/schema:"),
], position="top").run()
