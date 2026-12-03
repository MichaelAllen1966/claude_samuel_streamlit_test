"""SAMueL-3 Streamlit app: entry point.

Run locally from this folder with:
    streamlit run app.py
"""

import streamlit as st

st.set_page_config(page_title="SAMueL-3", page_icon="🧠", layout="wide")

pages = [
    st.Page(
        "app_pages/descriptive_stats.py",
        title="Descriptive statistics",
        icon=":material/bar_chart:",
        default=True,
    ),
    st.Page(
        "app_pages/thrombolysis_decisions.py",
        title="Thrombolysis decisions",
        icon=":material/compare_arrows:",
    ),
    st.Page(
        "app_pages/pathway_improvements.py",
        title="Pathway improvements",
        icon=":material/timeline:",
    ),
    st.Page(
        "app_pages/health_economics.py",
        title="Health economics",
        icon=":material/payments:",
    ),
]

pg = st.navigation(pages)
pg.run()
