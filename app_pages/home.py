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
     "nationally and for each team. "
     "*Experimental: under development.*", True),
    ("app_pages/health_economics.py", "Health economics", ":material/payments:",
     "Estimate the health and cost consequences of changes to stroke care.", False),
]

st.markdown(
    "SAMueL-3 uses national stroke audit data and machine learning to understand "
    "variation in stroke care between hospitals in England and Wales, and how care "
    "could be improved."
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

st.subheader("About the data")
st.markdown(
    "The app uses data from the Sentinel Stroke National Audit Programme (SSNAP). "
    "Patient-level data never leave the secure analysis environment: the app uses "
    "only aggregated statistics and trained models, and any statistic based on "
    "fewer than 10 patients is withheld."
)
