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
    # Plain-language overview of the project and every page, straight after Home
    # so new users find it first
    st.Page(
        "app_pages/plain_english_summary.py",
        title="Plain English summary",
        icon=":material/menu_book:",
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
    # Not live yet, so left out of the navigation for now (its placeholder
    # script stays in app_pages/): app_pages/health_economics.py (Health economics)
]

# Build the sidebar navigation and run whichever page is selected
pg = st.navigation(pages)

# Keep the logo and page links fixed at the top of the sidebar, so they stay
# visible when a page has many sidebar settings: only the settings part scrolls.
# The page banner (below) is kept at the top of the page in the same way.
# Uses Streamlit's own test ids for the sidebar parts (check after upgrades).
st.html("""
<style>
[data-testid="stSidebarContent"] {
    display: flex;
    flex-direction: column;
    overflow: hidden;
}
[data-testid="stSidebarHeader"], [data-testid="stSidebarNav"] {
    flex: 0 0 auto;
}
/* Less space between the sidebar logo and the page links (Streamlit's default
   is a fixed-height logo area plus a margin below it) */
[data-testid="stSidebarHeader"] {
    height: auto;
    min-height: 0;
    margin-bottom: 0;
    padding-top: 1rem;
    padding-bottom: 0.5rem;
}
[data-testid="stSidebarUserContent"] {
    flex: 1 1 auto;
    overflow-y: auto;
}
/* Banner and disclaimer stay at the very top of the page while it scrolls.
   Streamlit wraps the banner container in a layout wrapper of the same height, so
   the wrapper is the element made sticky. Opaque background so scrolled content
   passes underneath it. */
[data-testid="stLayoutWrapper"]:has(> .st-key-page_banner) {
    position: sticky;
    top: 0;
    z-index: 990;
    background-color: white;
    padding-top: 0.5rem;
    padding-bottom: 0.5rem;
}
/* Remove the empty space above the banner: Streamlit's toolbar is made
   transparent (its buttons stay on the right) and the page's top padding is cut. */
[data-testid="stHeader"] {
    background: transparent;
}
[data-testid="stMainBlockContainer"] {
    padding-top: 0.5rem;
}
</style>
""")

# SAMueL banner and disclaimer at the top of every page, drawn here once rather
# than in each page. The keyed container lets the CSS below keep them in view
# while the page scrolls.
with st.container(key="page_banner"):
    # Logo and disclaimer side by side in one row, to take less vertical space
    # than stacking them (the row stays fixed at the top of every page)
    logo_col, disclaimer_col = st.columns([1, 4], vertical_alignment="center")
    logo_col.image(str(ASSETS / "samuel_banner.svg"), width=220)
    # Disclaimer on every page, so no result is read as clinical advice
    disclaimer_col.warning(
        "**These results are not intended as a clinical decision aid.** They are for "
        "service improvement and education purposes only.",
        icon=":material/warning:",
    )

pg.run()
