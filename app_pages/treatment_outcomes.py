"""Page 3: Outcomes after thrombolysis and thrombectomy.

For a patient whose details are set in the sidebar, shows the predicted
discharge outcome (independent, dependent or dead) with no treatment,
thrombolysis only, thrombectomy only, or both, with treatment given at the
times set in the sidebar.

Uses only the model files in streamlit_data/treatment_outcomes/, made by
notebooks/03_treatment_outcome_model.ipynb. No patient-level data is used.
Treatment times are handled in 30-minute bands (see
app_utils/treatment_outcome_model.py for why).
"""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import xgboost as xgb

from app_utils.treatment_outcome_model import (
    LAST_THROMBECTOMY_BAND, LAST_THROMBOLYSIS_BAND, align_times, band_label, band_start,
    predict_banded)
from app_utils.prototypes import DEFAULT_PROTOTYPE, rename_prototypes

DATA_DIR = Path(__file__).resolve().parents[1] / "streamlit_data" / "treatment_outcomes"

# Outcome groups: independent, dependent, dead (Okabe-Ito palette, as on the
# Thrombolysis decisions page)
OUTCOME_COLOURS = ["#009E73", "#E69F00", "#555555"]

MRS_LABELS = {0: "0: no symptoms", 1: "1: no significant disability",
              2: "2: slight disability", 3: "3: moderate disability",
              4: "4: moderately severe disability", 5: "5: severe disability"}
# Ages are stored as the midpoint of 5-year bands, as in the audit data
AGE_BANDS = [37.5, 42.5, 47.5, 52.5, 57.5, 62.5, 67.5, 72.5, 77.5, 82.5, 87.5, 92.5]
# Toggles need True/False; the prototypes store 0/1
TOGGLES = ["afib_anticoagulant", "atrial_fibrillation", "diabetes"]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def model_files_version():
    """Modification times of the model files. Passed to the cached loader, so the
    model is reloaded whenever the files change: st.cache_resource would otherwise
    keep serving the old model after a retrained one is deployed."""
    return tuple((DATA_DIR / name).stat().st_mtime_ns for name in (
        "treatment_outcome_model.json", "treatment_outcome_model_info.json"))


@st.cache_resource
def load_model(files_version):
    """Load the model and its information file once per server and model version."""
    info = json.loads((DATA_DIR / "treatment_outcome_model_info.json").read_text())
    booster = xgb.Booster()
    booster.load_model(str(DATA_DIR / "treatment_outcome_model.json"))
    return booster, info


def age_label(age):
    """Label for a 5-year age band stored as its midpoint (72.5 -> '70 to 74')."""
    return f"{age - 2.5:.0f} to {age + 1.5:.0f}" if age < 92 else "90 or over"


booster, info = load_model(model_files_version())
OUTCOMES = info["outcomes"]
# Prototypes that differ only in arrival time are not offered: arrival and scan
# times here follow from the treatment times set in the sidebar. (Prototypes that
# differ only in onset-time precision, not a model input, are left out by notebook 03.)
PROTOTYPES = {name: p for name, p in rename_prototypes(info["prototypes"]).items()
              if "Late arrival" not in name}
# Extra prototypes for this page only: a severe stroke (NIHSS 20), with and without
# prior disability (mRS 2), each otherwise the same as the default prototype.
# Defined here rather than in the notebooks: prototypes are model inputs only, so
# adding them needs no retraining.
_base = PROTOTYPES[DEFAULT_PROTOTYPE]
EXTRA_PROTOTYPES = {
    "Severe stroke": {**_base, "stroke_severity": 20},
    "Severe stroke + Prior disability": {**_base, "stroke_severity": 20, "prior_disability": 2},
}
# Shown straight after the default prototype
_names = list(PROTOTYPES)
PROTOTYPES = {name: PROTOTYPES.get(name, EXTRA_PROTOTYPES.get(name))
              for name in _names[:1] + list(EXTRA_PROTOTYPES) + _names[1:]}
SCAN_TO_IVT = info["assumed_minutes"]["scan_to_thrombolysis"]
SCAN_TO_MT = info["assumed_minutes"]["scan_to_thrombectomy"]
MIN_NIHSS_MT = info["rules"]["min_nihss_for_thrombectomy"]
# Earliest bands offered: thrombolysis within 30 minutes of onset, or
# thrombectomy within an hour, is rare
FIRST_IVT_BAND, FIRST_MT_BAND = 30, 60
IVT_BANDS = list(range(FIRST_IVT_BAND, LAST_THROMBOLYSIS_BAND + 1, 30))
MT_BANDS = list(range(FIRST_MT_BAND, LAST_THROMBECTOMY_BAND + 1, 30))


# ---------------------------------------------------------------------------
# Sidebar: patient details and treatment times
# ---------------------------------------------------------------------------

def set_patient(prototype):
    """Set every patient-detail widget to the values of a prototype, and the
    treatment times to the defaults for its onset-to-scan time."""
    p = PROTOTYPES[prototype]
    for feature, value in p.items():
        st.session_state[f"to_{feature}"] = bool(value) if feature in TOGGLES else value
    scan = p["onset_to_arrival_time"] + p["arrival_to_scan_time"]
    ivt = min(max(band_start(scan + SCAN_TO_IVT), FIRST_IVT_BAND), LAST_THROMBOLYSIS_BAND)
    mt = min(max(band_start(scan + SCAN_TO_MT), FIRST_MT_BAND), LAST_THROMBECTOMY_BAND)
    st.session_state["to_ivt_band"], st.session_state["to_mt_band"] = ivt, mt


def load_prototype():
    """Callback for the prototype selector."""
    set_patient(st.session_state["to_prototype"])


# First visit (or a prototype no longer offered): start from the highly
# thrombolysable patient.
# Keys start with "to_" so they do not clash with the Thrombolysis decisions page.
if st.session_state.get("to_prototype") not in PROTOTYPES or "to_ivt_band" not in st.session_state:
    st.session_state["to_prototype"] = DEFAULT_PROTOTYPE
    set_patient(DEFAULT_PROTOTYPE)

# Inputs added after some prototypes were saved start as "no"
st.session_state.setdefault("to_diabetes", False)

with st.sidebar:
    # Treatment times first: they are what users change most. NIHSS is read from
    # session state because its slider comes later in the sidebar.
    st.header("Treatment times")
    st.caption("Minutes after stroke onset, in 30-minute bands.")
    st.select_slider("Thrombolysis", IVT_BANDS, key="to_ivt_band", format_func=band_label)
    mt_possible = st.session_state["to_stroke_severity"] >= MIN_NIHSS_MT
    st.select_slider("Thrombectomy", MT_BANDS, key="to_mt_band", format_func=band_label,
                     disabled=not mt_possible)
    if not mt_possible:
        st.caption(f"Thrombectomy is not offered for NIHSS of {MIN_NIHSS_MT - 1} or less.")

    st.header("Patient details")
    st.selectbox("Start from a patient prototype", list(PROTOTYPES), key="to_prototype",
                 on_change=load_prototype,
                 help="Sets all the details below; you can then change any of them.")
    st.slider("Stroke severity (NIHSS, 0-42)", 0, 42, key="to_stroke_severity")
    st.selectbox("Disability before the stroke (mRS)", list(MRS_LABELS),
                 format_func=MRS_LABELS.get, key="to_prior_disability")
    st.selectbox("Age (years)", AGE_BANDS, format_func=age_label, key="to_age")
    st.selectbox("Ethnicity", info["ethnicities"], key="to_ethnicity",
                 format_func=lambda e: "Other or not known" if e == "Other/NK" else e)
    st.toggle("Atrial fibrillation", key="to_atrial_fibrillation")
    st.toggle("Taking anticoagulants for atrial fibrillation", key="to_afib_anticoagulant")
    st.toggle("Diabetes", key="to_diabetes")


ivt_band = st.session_state["to_ivt_band"]
mt_band = st.session_state["to_mt_band"] if mt_possible else None
# With both treatments, thrombectomy cannot come before thrombolysis
both_mt_band = max(mt_band, ivt_band) if mt_band is not None else None

# The patient's arrival and scan times follow from the thrombolysis time (scan
# 15 minutes before it), so 'no treatment' is the same patient as 'thrombolysis'.
# Arrival-to-scan time comes from the prototype. Treated scenarios are aligned
# in the same way inside the model code (align_times).
# A setting missing from session state (for example, a model input added after
# the page was opened) falls back to the default prototype instead of failing
_default = PROTOTYPES[DEFAULT_PROTOTYPE]
patient = {f: float(st.session_state.get(f"to_{f}", _default.get(f, 0)))
           for f in info["patient_features"]}
patient["ethnicity"] = st.session_state["to_ethnicity"]
patient = align_times(patient, ivt_band + 15, None, info["assumed_minutes"])


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

st.title("Outcomes after thrombolysis and thrombectomy")
st.markdown(
    "A machine learning model predicts a patient's likely outcome when they leave "
    "hospital, with no treatment, with thrombolysis (clot-dissolving medicine), with "
    "thrombectomy (mechanical clot removal), or with both. Set the patient's details "
    "and the treatment times in the sidebar."
)
st.markdown(
    "**How to use this page.** Set the patient's details and the treatment times in "
    "the sidebar. Each bar shows the chance of each outcome at discharge with one "
    "treatment option. Compare the green (independent) part of the bars to see how "
    "much each treatment might help; move the treatment times later to see the "
    "effect of delay."
)
st.caption(
    "Predictions show what happened to similar patients in national audit data. They "
    "are not proven treatment effects: see *About the model* at the foot of the page."
)


# --- Outcomes under each treatment ------------------------------------------------------
st.header("What would the patient outcomes likely be?")
# Thrombolysis after thrombectomy hardly ever happens in the data, so the model
# cannot say what it would mean: warn, and use the nearest scenario it knows
if mt_band is not None and ivt_band > mt_band:
    st.warning(
        "Thrombolysis is set later than thrombectomy. This is outside the model's "
        "competence: it was trained on patients whose thrombectomy, if given, was at "
        "or after thrombolysis. For *both*, thrombectomy is shown at the thrombolysis "
        f"time ({band_label(ivt_band)}).", icon=":material/warning:")
scenarios = {"No treatment": predict_banded(booster, info, patient)}
if ivt_band is not None:
    scenarios[f"Thrombolysis only ({band_label(ivt_band)})"] = predict_banded(
        booster, info, patient, ivt_band=ivt_band)
if mt_band is not None:
    scenarios[f"Thrombectomy only ({band_label(mt_band)})"] = predict_banded(
        booster, info, patient, mt_band=mt_band)
if both_mt_band is not None:
    scenarios[f"Both ({band_label(ivt_band)}, then {band_label(both_mt_band)})"] = (
        predict_banded(booster, info, patient, ivt_band=ivt_band, mt_band=both_mt_band))

table = pd.DataFrame(scenarios, index=OUTCOMES).T * 100
outcomes = (table.reset_index().melt(id_vars="index", var_name="outcome", value_name="percent")
            .rename(columns={"index": "scenario"}))
outcome_chart = alt.Chart(outcomes).mark_bar().encode(
    x=alt.X("percent:Q", stack="zero", title="Probability (%)",
            scale=alt.Scale(domain=[0, 100]), axis=alt.Axis(values=list(range(0, 101, 10)))),
    y=alt.Y("scenario:N", sort=list(scenarios), title=None,
            axis=alt.Axis(labelLimit=400)),   # Long labels would otherwise be cut off
    color=alt.Color("outcome:N", title=None,
                    scale=alt.Scale(domain=OUTCOMES, range=OUTCOME_COLOURS),
                    legend=alt.Legend(orient="bottom")),
    order=alt.Order("outcome_order:Q"),
    tooltip=[alt.Tooltip("scenario:N", title="Treatment"),
             alt.Tooltip("outcome:N", title="Outcome"),
             alt.Tooltip("percent:Q", title="Probability (%)", format=".1f")],
).transform_calculate(
    # Keep independent, dependent, dead in that order within each bar
    outcome_order=f"indexof({json.dumps(OUTCOMES)}, datum.outcome)"
).properties(height=alt.Step(40))   # Fixed height per row, so labels are readable
st.altair_chart(outcome_chart, width="stretch")

summary = "; ".join(f"{name.split(' (')[0].lower()} **{row.iloc[0]:.0f}%**"
                    for name, row in table.iterrows())
st.markdown(f"Probability of being independent (mRS 0-2) at discharge: {summary}.")
st.caption(
    "Green: independent (mRS 0-2). Orange: dependent (mRS 3-5). Grey: died (mRS 6). "
    "Later treatment usually shrinks the green part, showing the cost of delay."
)
with st.expander("Show as a table"):
    st.dataframe(table.round(1), width="stretch")

# --- About the model --------------------------------------------------------------------------
with st.expander("About the model"):
    years = info["cohort_years"]
    perf = info["cross_validated_performance"]
    st.markdown(
        f"""
**Data.** {info['cohort_admissions']:,} admissions with ischaemic stroke (stroke caused by
a blocked artery) in England and Wales, {years[0]} to {years[1]}, with disability at
discharge recorded (Sentinel Stroke National Audit Programme).

**Model.** An XGBoost model (a machine learning method that combines many decision trees),
with settings tuned using Optuna. It predicts the probability of three outcomes at
discharge: independent (modified Rankin Scale, mRS, 0 to 2), dependent (mRS 3 to 5) and
dead (mRS 6). It uses the patient details in the sidebar, whether thrombolysis and
thrombectomy were given, and the time from stroke onset to each treatment. Stroke team is
not used.

**Performance** (5-fold cross-validation). The model is well calibrated: predicted and
observed proportions agree closely, overall and for each treatment group. Area under the
ROC curve (1 is perfect, 0.5 is chance): independent {perf['auc_0']:.2f}, dependent
{perf['auc_1']:.2f}, dead {perf['auc_2']:.2f}.

**Assumptions used on this page.** The patient's arrival and scan times are set from the
treatment times: the scan is {SCAN_TO_IVT} minutes before thrombolysis (or, for
thrombectomy alone, {SCAN_TO_MT} minutes before thrombectomy, the median in the data,
which includes transfers to another hospital). Thrombectomy
is not given before thrombolysis, nor for NIHSS of {MIN_NIHSS_MT - 1} or less. Predictions
are averaged over each 30-minute band of treatment time, because tree-based models change
in steps and some times have few patients.

**Cautions.**
- Predictions show associations in audit data, not proven effects of treatment.
- The data do not record whether a patient has a large vessel occlusion (a blockage in a
  large artery), which is needed for thrombectomy. Almost everyone who had thrombectomy
  had one, so predictions with thrombectomy are best read as outcomes for patients like
  those selected for it.
- Outcome is disability at discharge, not at 90 days.
"""
    )
