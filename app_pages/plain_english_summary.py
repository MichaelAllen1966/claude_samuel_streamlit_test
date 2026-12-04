"""Plain English summary: what the SAMueL-3 project and each page of the app
are for, written for readers without a statistics or data science background.

Kept short on purpose: one overview, then a few sentences per page saying what
question it answers, how, and the main caution. Figures that change when the
models are rerun (years, numbers of patients) are read from the information
files in streamlit_data/, so this page stays correct after a rerun.
"""

import json
from pathlib import Path

import streamlit as st

DATA_DIR = Path(__file__).resolve().parents[1] / "streamlit_data"


def read_info(name):
    """A model's information file (written by the notebooks and scripts that
    make the app's data)."""
    return json.loads((DATA_DIR / name).read_text())


def years(info):
    """'first to last' years of the data behind a model (the model files call
    them cohort_years; the pathway file calls them years)."""
    span = info.get("cohort_years") or info["years"]
    return f"{span[0]} to {span[-1]}"


thrombolysis = read_info("thrombolysis/thrombolysis_model_info.json")
outcomes = read_info("treatment_outcomes/treatment_outcome_model_info.json")
pathway = read_info("pathway/pathway_info.json")

st.title("Plain English summary")

st.header("The project")
st.markdown(
    """
Stroke care varies between hospitals. Some hospitals give clot-dissolving
treatment (**thrombolysis**) to more of their patients than others, some treat
patients faster, and access to clot removal (**thrombectomy**) depends partly on
where a patient first arrives.

**SAMueL-3** (Stroke Audit Machine Learning) uses information that every stroke
team in England and Wales sends to the national stroke audit (SSNAP) to ask:

- How do stroke teams differ in their patients, treatment and outcomes?
- Would teams make the same treatment decision for the same patient?
- How much does treatment, and treating sooner, change a patient's outcome?
- Which changes to the emergency pathway would help the most patients?

The app shows the answers for clinicians and service leads. It uses only
summary figures and trained models: no information about individual patients
is in the app, and team names are hidden on the pages that model teams'
decisions and pathways.

**What it cannot do.** The results describe what happened in practice. They
are not a guide to treating an individual patient, and differences between
teams can have many causes, including the patients they see.
"""
)

st.header("The pages")

st.subheader("Descriptive statistics")
st.markdown(
    """
**Question:** how do stroke teams compare?

Tables and charts of each team's patients (age, stroke severity and so on),
how quickly they are seen and scanned, how often thrombolysis and thrombectomy
are used, and outcomes at discharge, compared with England and Wales as a whole.
A *funnel plot* shows which teams differ by more than chance would explain.

**Bear in mind:** the figures are not adjusted for differences in patients
between teams.
"""
)
st.page_link("app_pages/descriptive_stats.py", label="Go to Descriptive statistics",
             icon=":material/bar_chart:")

st.subheader("Thrombolysis decisions")
st.markdown(
    f"""
**Question:** would different teams make the same thrombolysis decision for
the same patient?

A machine learning model learned how each team decided about thrombolysis for
{thrombolysis['cohort_admissions']:,} patients ({years(thrombolysis)}). You
describe a patient, and the model predicts how likely each team would be to
give thrombolysis. *Benchmark teams* are the teams most willing to use
thrombolysis. The page also predicts the patient's likely outcome with and
without thrombolysis.

**Bear in mind:** the model learns what teams *did*, not what they *should* do,
and cannot see everything a clinician sees (such as brain scan details).
"""
)
st.page_link("app_pages/thrombolysis_decisions.py", label="Go to Thrombolysis decisions",
             icon=":material/compare_arrows:")

st.subheader("Outcomes after treatment")
st.markdown(
    f"""
**Question:** how much might treatment change a patient's outcome, and how much
does delay matter?

A model learned from {outcomes['cohort_admissions']:,} patients with
ischaemic stroke ({years(outcomes)}) how outcomes at discharge (independent,
dependent or died) relate to a patient's details and to whether, and when,
they had thrombolysis or thrombectomy. You describe a patient and the treatment
times, and see their likely outcome with each treatment option.

**Bear in mind:** this shows what happened to similar patients, not a proven
treatment effect, and the outcome is at discharge rather than three months.
"""
)
st.page_link("app_pages/treatment_outcomes.py", label="Go to Outcomes after treatment",
             icon=":material/healing:")

st.subheader("Pathway improvements")
st.markdown(
    f"""
**Question:** which changes to the emergency pathway would help the most
patients, nationally and at each team?

A computer simulation replays each team's patients arriving by ambulance
({pathway['admissions']:,} admissions, {years(pathway)}) through the pathway:
onset, arrival, scan and treatment, using each team's own times and rates. It
then tries changes such as faster scanning and treatment, recording the time
of stroke onset more often, making thrombolysis decisions as benchmark teams
would, and quicker access to thrombectomy. For each change it estimates how
many more patients would be treated and how many more would leave hospital
with little or no disability. Choose a team to see its own possible
improvements.

**Bear in mind:** results are estimates from a model, best used to see which
changes matter most; they are not a forecast for any individual patient.
"""
)
st.page_link("app_pages/pathway_improvements.py", label="Go to Pathway improvements",
             icon=":material/timeline:")
