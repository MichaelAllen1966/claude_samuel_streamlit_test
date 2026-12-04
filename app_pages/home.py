"""Home page: what the app is for, and a short description of each page.

The SAMueL banner shown above this page is added for every page in app.py.

The page links use st.page_link with the same script paths as in app.py, so
they always point to the pages registered in the navigation.
"""

import json
from pathlib import Path

import streamlit as st

DATA_DIR = Path(__file__).resolve().parents[1] / "streamlit_data"


def model_years(info_file):
    """'first to last' years of the data a model was trained on, read from its
    information file so the home page stays right when a model is retrained."""
    years = json.loads((DATA_DIR / info_file).read_text())["cohort_years"]
    return f"{years[0]} to {years[-1]}"


# (script, title, icon, description, available yet?)
PAGES = [
    ("app_pages/descriptive_stats.py", "Descriptive statistics", ":material/bar_chart:",
     "Compare stroke teams' patients and performance, including the use and timing "
     "of thrombolysis and thrombectomy (2023 to 2025). Includes a map of teams, "
     "funnel plots, and downloadable tables.", True),
    ("app_pages/thrombolysis_decisions.py", "Thrombolysis decisions",
     ":material/compare_arrows:",
     "See how likely each stroke team would be to give thrombolysis to the same "
     "patient, using a machine learning model of "
     f"{model_years('thrombolysis/thrombolysis_model_info.json')} decisions, with the "
     "patient's predicted outcome with and without thrombolysis.", True),
    ("app_pages/treatment_outcomes.py", "Outcomes after treatment", ":material/healing:",
     "See a patient's likely discharge outcome with no treatment, thrombolysis, "
     "thrombectomy, or both, and how it changes with time to treatment, using a "
     "machine learning model of "
     f"{model_years('treatment_outcomes/treatment_outcome_model_info.json')} admissions.",
     True),
    ("app_pages/pathway_improvements.py", "Pathway improvements", ":material/timeline:",
     "Simulate how faster treatment, better recording of onset time, benchmark "
     "thrombolysis decisions and quicker access to thrombectomy could change "
     "treatment use and patient outcomes for patients arriving by ambulance, "
     "nationally and for each team.", True),
]

# Link to the plain-language overview first, directly under the banner, so new
# users see it before anything else
# Streamlit draws page links smaller than body text; the keyed container lets
# this one be shown larger than the paragraphs below it, so it stands out
st.html("""<style>
.st-key-summary_link [data-testid="stPageLink"] p { font-size: 20pt; }
</style>""")
with st.container(key="summary_link"):
    st.page_link("app_pages/plain_english_summary.py",
                 label="**Read a full plain English summary → Here**",
                 icon=":material/menu_book:")

st.markdown(
    "SAMueL-3 uses national stroke audit data and machine learning to understand "
    "variation in stroke care between hospitals in England and Wales, and how care "
    "could be improved."
)
st.markdown(
    "It is for clinicians and service leads. Use it to see how a stroke team compares "
    "with others, how thrombolysis decisions vary between teams for the same patient, "
    "what outcomes a patient might expect with treatment, and where changes to the "
    "emergency pathway could help most patients. Results come from routine audit "
    "data: they describe what happened in practice, not what should happen for an "
    "individual patient."
)

# Two cards per row keeps each description short and easy to scan
st.subheader("Pages")
for row_start in range(0, len(PAGES), 2):
    columns = st.columns(2)
    for column, (script, title, icon, description, available) in zip(
            columns, PAGES[row_start:row_start + 2]):
        with column.container(border=True):
            if available:
                st.page_link(script, label=f"**{title}**", icon=icon)   # Bold title
                st.markdown(description)
            else:
                # Pages not yet live are not in the navigation, so they cannot be
                # linked: shown in grey, so they read as not available
                st.markdown(f":gray[{icon} **{title}**]")
                st.markdown(f":gray[*Coming soon.* {description}]")

# Plain-language definitions of the terms used across the pages, for readers
# who are not familiar with the methods
with st.expander("Key terms used in this app"):
    st.markdown(
        """
- **Thrombolysis (IVT):** clot-dissolving medicine. **Thrombectomy (MT):**
  mechanical removal of the clot.
- **Thrombectomy centre:** a stroke team that provides thrombectomy itself.
  **IVT-only unit:** a team that gives thrombolysis but transfers patients
  elsewhere for thrombectomy.
- **NIHSS:** stroke severity, 0 (none) to 42 (most severe).
- **mRS (modified Rankin Scale):** disability, 0 (no symptoms) to 6 (death).
  mRS 0-1: no significant disability; mRS 0-2: independent.
- **Benchmark teams:** the teams a machine learning model predicts would be
  most willing to give thrombolysis to the same patients.
- **Median and IQR:** the middle value, and the range of the middle half of
  patients (interquartile range).
- **95% interval:** the range within which the true value is likely to lie
  (or, for simulations, the spread across repeated runs).
- **Simulation:** a computer model that replays each team's patients through
  the pathway, so the effect of changes can be estimated.
"""
    )

st.subheader("About the data")
st.markdown(
    "The app uses data from the Sentinel Stroke National Audit Programme (SSNAP). "
    "Patient-level data never leave the secure analysis environment: the app uses "
    "only aggregated statistics and trained models, and any statistic based on "
    "fewer than 10 patients is withheld."
)
st.markdown(
    "All the original research behind this app (analysis code and notebooks) may be "
    "found at [github.com/samuel-book/samuel-3](https://github.com/samuel-book/samuel-3)."
)
