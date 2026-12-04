"""SAMueL-3 Streamlit app: entry point.

Run locally from this folder with:
    streamlit run app.py
"""

from pathlib import Path

import streamlit as st

# Browser tab title and icon; wide layout gives tables and charts more room
st.set_page_config(page_title="SAMueL-3", page_icon="🧠", layout="wide")

# SAMueL logo (wordmark) at the top left of every page
ASSETS = Path(__file__).resolve().parent / "app_assets"
st.logo(str(ASSETS / "samuel_logo.svg"), size="large")

# Pages shown in the sidebar, in order. Each page is a separate script in
# app_pages/; the Home page opens first.
pages = [
    st.Page(
        "app_pages/home.py",
        title="Home",
        icon=":material/home:",
        default=True,
    ),
    st.Page(
        "app_pages/descriptive_stats.py",
        title="Descriptive statistics",
        icon=":material/bar_chart:",
    ),
    st.Page(
        "app_pages/thrombolysis_decisions.py",
        title="Thrombolysis decisions",
        icon=":material/compare_arrows:",
    ),
    st.Page(
        "app_pages/treatment_outcomes.py",
        title="Outcomes after treatment",
        icon=":material/healing:",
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

# Build the sidebar navigation and run whichever page is selected
pg = st.navigation(pages)

# SAMueL banner at the top of every page, drawn here once rather than in each page
st.image(str(ASSETS / "samuel_banner.svg"), width=220)

# Disclaimer on every page, so no result is read as clinical advice
st.warning(
    "**These results are not intended as a clinical decision aid.** They are for "
    "research and teaching purposes only.",
    icon=":material/warning:",
)

pg.run()
