"""Plain English summaries of each page: the single source for the "Plain
English summary" box at the top of each page and for the Plain English summary
page, so the two never say different things.

Each summary says what question the page answers, how, and the main thing to
bear in mind, for readers without a statistics or data science background.
Figures that change when the models are rerun (years, numbers of patients) are
read from the information files in streamlit_data/, so the text stays correct
after a rerun.
"""

import json
from pathlib import Path

import streamlit as st

DATA_DIR = Path(__file__).resolve().parents[1] / "streamlit_data"


def _read_info(name):
    """A model's information file (written by the notebooks and scripts that
    make the app's data)."""
    return json.loads((DATA_DIR / name).read_text())


def _years(info):
    """'first to last' years of the data behind a model (the model files call
    them cohort_years; the pathway file calls them years)."""
    span = info.get("cohort_years") or info["years"]
    return f"{span[0]} to {span[-1]}"


def summaries():
    """Summary text for each page, keyed by page script name. Built when called
    (not at import) so it always reflects the current information files."""
    thrombolysis = _read_info("thrombolysis/thrombolysis_model_info.json")
    outcomes = _read_info("treatment_outcomes/treatment_outcome_model_info.json")
    pathway = _read_info("pathway/pathway_info.json")
    return {
        "descriptive_stats": {
            "title": "Descriptive statistics",
            "question": "how do stroke teams compare?",
            "how": (
                "Tables and charts of each team's patients (age, stroke severity "
                "and so on), how quickly they are seen and scanned, how often "
                "thrombolysis and thrombectomy are used, and outcomes at discharge, "
                "compared with England and Wales as a whole. A *funnel plot* shows "
                "which teams differ by more than chance would explain."),
            "caution": ("the figures are not adjusted for differences in patients "
                        "between teams."),
        },
        "thrombolysis_decisions": {
            "title": "Thrombolysis decisions",
            "question": ("would different teams make the same thrombolysis "
                         "decision for the same patient?"),
            "how": (
                f"A machine learning model learned how each team decided about "
                f"thrombolysis for {thrombolysis['cohort_admissions']:,} patients "
                f"({_years(thrombolysis)}). You describe a patient, and the model "
                f"predicts how likely each team would be to give thrombolysis. "
                f"*Benchmark teams* are the teams most willing to use thrombolysis. "
                f"The page also predicts the patient's likely outcome with and "
                f"without thrombolysis."),
            "caution": (
                "the model learns what teams *did*, not what they *should* do, and "
                "cannot see everything a clinician sees (such as brain scan "
                "details). It is not a recommendation for an individual patient."),
        },
        "treatment_outcomes": {
            "title": "Outcomes after treatment",
            "question": ("how much might treatment change a patient's outcome, and "
                         "how much does delay matter?"),
            "how": (
                f"A model learned from {outcomes['cohort_admissions']:,} patients "
                f"with ischaemic stroke ({_years(outcomes)}) how outcomes at "
                f"discharge (independent, dependent or died) relate to a patient's "
                f"details and to whether, and when, they had thrombolysis or "
                f"thrombectomy. You describe a patient and the treatment times, and "
                f"see their likely outcome with each treatment option."),
            "caution": (
                "this shows what happened to similar patients, not a proven "
                "treatment effect, and the outcome is at discharge rather than "
                "three months."),
        },
        "pathway_improvements": {
            "title": "Pathway improvements",
            "question": ("which changes to the emergency pathway would help the "
                         "most patients, nationally and at each team?"),
            "how": (
                f"A computer simulation replays each team's patients arriving by "
                f"ambulance ({pathway['admissions']:,} admissions, "
                f"{_years(pathway)}) through the pathway: onset, arrival, scan and "
                f"treatment, using each team's own times and rates. It then tries "
                f"changes such as faster scanning and treatment, recording the time "
                f"of stroke onset more often, making thrombolysis decisions as "
                f"benchmark teams would, and quicker access to thrombectomy. For each "
                f"change it estimates how many more patients would be treated and "
                f"how many more would leave hospital with little or no disability. "
                f"Choose a team to see its own possible improvements."),
            "caution": (
                "results are estimates from a model, best used to see which changes "
                "matter most; they are not a forecast for any individual patient."),
        },
    }


def summary_markdown(page):
    """Question, how it works and caution for one page, as markdown."""
    s = summaries()[page]
    return (f"**Question:** {s['question']}\n\n{s['how']}\n\n"
            f"**Bear in mind:** {s['caution']}")


def show_summary(page):
    """The Plain English summary box shown at the top of a page."""
    with st.container(border=True):
        st.subheader("Plain English summary")
        st.markdown(summary_markdown(page))
