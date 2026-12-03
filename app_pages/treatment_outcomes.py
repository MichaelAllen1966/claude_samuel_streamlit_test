"""Page 3: Outcomes after thrombolysis and thrombectomy.

For a patient whose details are set in the sidebar, shows the predicted
discharge outcome (independent, dependent or dead) with no treatment,
thrombolysis only, thrombectomy only, or both, and how the predicted outcome
changes with time to treatment.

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
    LAST_THROMBECTOMY_BAND, LAST_THROMBOLYSIS_BAND, band_label, band_start,
    predict_banded, time_curves)

DATA_DIR = Path(__file__).resolve().parents[1] / "streamlit_data" / "treatment_outcomes"

# Outcome groups: independent, dependent, dead (Okabe-Ito palette, as on the
# Thrombolysis decisions page)
OUTCOME_COLOURS = ["#009E73", "#E69F00", "#555555"]
# Treatments (Okabe-Ito palette, colour-blind-safe)
TREATMENT_COLOURS = {"Thrombolysis only": "#E69F00", "Thrombectomy only": "#0072B2",
                     "Both": "#009E73"}

MRS_LABELS = {0: "0: no symptoms", 1: "1: no significant disability",
              2: "2: slight disability", 3: "3: moderate disability",
              4: "4: moderately severe disability", 5: "5: severe disability"}
# Ages are stored as the midpoint of 5-year bands, as in the audit data
AGE_BANDS = [37.5, 42.5, 47.5, 52.5, 57.5, 62.5, 67.5, 72.5, 77.5, 82.5, 87.5, 92.5]
# Toggles need True/False; the prototypes store 0/1
TOGGLES = ["precise_onset_known", "onset_during_sleep", "afib_anticoagulant",
           "atrial_fibrillation"]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

@st.cache_resource
def load_model():
    """Load the model and its information file once per server."""
    info = json.loads((DATA_DIR / "treatment_outcome_model_info.json").read_text())
    booster = xgb.Booster()
    booster.load_model(str(DATA_DIR / "treatment_outcome_model.json"))
    return booster, info


@st.cache_data(show_spinner=False)
def cached_curves(patient_items, first_band, ivt_band_for_both, allow_ivt, allow_mt):
    """Time curves for one patient. Cached because each curve needs many
    predictions, and the patient (passed as a hashable tuple) often stays the
    same while the user changes other settings."""
    booster, info = load_model()
    return time_curves(booster, info, dict(patient_items), first_band, ivt_band_for_both,
                       allow_thrombolysis=allow_ivt, allow_thrombectomy=allow_mt)


def age_label(age):
    """Label for a 5-year age band stored as its midpoint (72.5 -> '70 to 74')."""
    return f"{age - 2.5:.0f} to {age + 1.5:.0f}" if age < 92 else "90 or over"


booster, info = load_model()
OUTCOMES = info["outcomes"]
PROTOTYPES = info["prototypes"]
SCAN_TO_IVT = info["assumed_minutes"]["scan_to_thrombolysis"]
SCAN_TO_MT = info["assumed_minutes"]["scan_to_thrombectomy"]
MIN_NIHSS_MT = info["rules"]["min_nihss_for_thrombectomy"]


# ---------------------------------------------------------------------------
# Sidebar: patient details
# ---------------------------------------------------------------------------

def set_patient(prototype):
    """Set every patient-detail widget to the values of a prototype."""
    for feature, value in PROTOTYPES[prototype].items():
        st.session_state[f"to_{feature}"] = bool(value) if feature in TOGGLES else value


def load_prototype():
    """Callback for the prototype selector."""
    set_patient(st.session_state["to_prototype"])


# First visit: start from the ideal patient. Keys start with "to_" so they do
# not clash with the Thrombolysis decisions page, which has its own patient.
if "to_prototype" not in st.session_state:
    st.session_state["to_prototype"] = "Ideal"
    set_patient("Ideal")

with st.sidebar:
    st.header("Patient details")
    st.selectbox("Start from a patient prototype", list(PROTOTYPES), key="to_prototype",
                 on_change=load_prototype,
                 help="Sets all the details below; you can then change any of them.")
    st.slider("Onset to arrival (minutes)", 0, 600, step=5, key="to_onset_to_arrival_time")
    st.slider("Arrival to scan (minutes)", 0, 240, step=5, key="to_arrival_to_scan_time")
    st.slider("Stroke severity (NIHSS, 0-42)", 0, 42, key="to_stroke_severity")
    st.selectbox("Disability before the stroke (mRS)", list(MRS_LABELS),
                 format_func=MRS_LABELS.get, key="to_prior_disability")
    st.selectbox("Age (years)", AGE_BANDS, format_func=age_label, key="to_age")
    st.selectbox("Ethnicity", info["ethnicities"], key="to_ethnicity",
                 format_func=lambda e: "Other or not known" if e == "Other/NK" else e)
    st.toggle("Onset time known precisely", key="to_precise_onset_known",
              help="Off: the onset time is a best estimate.")
    st.toggle("Stroke began during sleep", key="to_onset_during_sleep")
    st.toggle("Atrial fibrillation", key="to_atrial_fibrillation")
    st.toggle("Taking anticoagulants for atrial fibrillation", key="to_afib_anticoagulant")

patient = {f: float(st.session_state[f"to_{f}"]) for f in info["patient_features"]}
patient["ethnicity"] = st.session_state["to_ethnicity"]
scan_time = patient["onset_to_arrival_time"] + patient["arrival_to_scan_time"]

# Treatment rules (as used to train and check the model in notebook 03)
first_ivt_band = band_start(scan_time + SCAN_TO_IVT)
ivt_possible = first_ivt_band <= LAST_THROMBOLYSIS_BAND   # Up to 4.5 hours after onset
mt_possible = patient["stroke_severity"] >= MIN_NIHSS_MT
first_mt_band = band_start(scan_time + SCAN_TO_IVT)   # Not before thrombolysis could be given
mt_possible = mt_possible and first_mt_band <= LAST_THROMBECTOMY_BAND


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

st.title("Outcomes after thrombolysis and thrombectomy")
st.markdown(
    "A machine learning model predicts a patient's likely outcome when they leave "
    "hospital, with no treatment, with thrombolysis (clot-dissolving medicine), with "
    "thrombectomy (mechanical clot removal), or with both. Set the patient's details "
    "in the sidebar and the treatment times below."
)
st.caption(
    "Predictions show what happened to similar patients in national audit data. They "
    "are not proven treatment effects: see *About the model* at the foot of the page."
)

# --- Treatment times ----------------------------------------------------------------
st.header("When is treatment given?")
st.markdown(
    f"This patient is scanned **{scan_time:.0f} minutes** after stroke onset. Times are "
    "grouped into 30-minute bands, because the model cannot reliably tell apart "
    "outcomes a few minutes apart."
)
col_ivt, col_mt = st.columns(2)
ivt_band = mt_band = None
with col_ivt:
    if ivt_possible:
        options = list(range(first_ivt_band, LAST_THROMBOLYSIS_BAND + 1, 30))
        # No key: the selection resets to the default when the patient's times change
        ivt_band = st.select_slider("Thrombolysis (minutes after onset)", options,
                                    value=first_ivt_band, format_func=band_label)
        st.caption(f"Default: {SCAN_TO_IVT} minutes after the scan.")
    else:
        st.info("Thrombolysis is not shown: it would be more than 4.5 hours after onset.",
                icon=":material/schedule:")
with col_mt:
    if mt_possible:
        options = list(range(first_mt_band, LAST_THROMBECTOMY_BAND + 1, 30))
        default = min(band_start(scan_time + SCAN_TO_MT), LAST_THROMBECTOMY_BAND)
        mt_band = st.select_slider("Thrombectomy (minutes after onset)", options,
                                   value=default, format_func=band_label)
        st.caption(f"Default: {SCAN_TO_MT} minutes after the scan, the median in the "
                   "data (this includes transfers to another hospital).")
    elif patient["stroke_severity"] < MIN_NIHSS_MT:
        st.info(f"Thrombectomy is not shown: it is not offered for NIHSS of "
                f"{MIN_NIHSS_MT - 1} or less.", icon=":material/info:")
    else:
        st.info("Thrombectomy is not shown: it would be more than 12 hours after onset.",
                icon=":material/schedule:")

# With both treatments, thrombectomy cannot come before thrombolysis
both_mt_band = max(mt_band, ivt_band) if (ivt_band is not None and mt_band is not None) else None

# --- Outcomes under each treatment ------------------------------------------------------
st.header("What would the patient outcomes likely be?")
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
if both_mt_band is not None and both_mt_band != mt_band:
    st.caption("For *both*, thrombectomy has been moved so that it is not before "
               "thrombolysis.")
with st.expander("Show as a table"):
    st.dataframe(table.round(1), width="stretch")

# --- Effect of timing ---------------------------------------------------------------------
st.header("How do outcomes change with time to treatment?")
if not (ivt_possible or mt_possible):
    st.info("Neither treatment is possible for this patient at these times.")
else:
    outcome_shown = st.radio("Outcome", OUTCOMES, horizontal=True, key="to_curve_outcome")
    curves = cached_curves(tuple(sorted(patient.items())), first_ivt_band,
                           ivt_band if ivt_possible else None, ivt_possible, mt_possible)
    curves = curves.assign(percent=100 * curves[outcome_shown],
                           band_end=curves["band_start"] + 30)
    curves["treatment"] = curves["treatment"].replace(
        {"Both": f"Both (thrombolysis {band_label(ivt_band)})" if ivt_band is not None else "Both"})
    domain = [t for t in curves["treatment"].unique()]
    colours = [TREATMENT_COLOURS[t.split(" (")[0]] for t in domain]
    none_pct = 100 * scenarios["No treatment"][OUTCOMES.index(outcome_shown)]

    # One flat line per 30-minute band, so the chart shows the bands used
    bands = alt.Chart(curves).mark_rule(strokeWidth=4).encode(
        x=alt.X("band_start:Q", title="Time of treatment (minutes after onset; for "
                                      "'Both', time of thrombectomy)",
                scale=alt.Scale(domain=[0, 720]),
                axis=alt.Axis(values=list(range(0, 721, 60)))),   # Hourly ticks
        x2="band_end:Q",
        y=alt.Y("percent:Q", title=f"{outcome_shown} (%)", scale=alt.Scale(domain=[0, 100]),
                axis=alt.Axis(values=list(range(0, 101, 20)))),
        color=alt.Color("treatment:N", title=None, scale=alt.Scale(domain=domain, range=colours),
                        legend=alt.Legend(orient="bottom", labelLimit=400)),
        tooltip=[alt.Tooltip("treatment:N", title="Treatment"),
                 alt.Tooltip("band:N", title="Time band"),
                 alt.Tooltip("percent:Q", title="Probability (%)", format=".1f")],
    )
    no_treatment = alt.Chart(pd.DataFrame({"y": [none_pct]})).mark_rule(
        strokeDash=[6, 4], color="#8c8c8c").encode(y="y:Q")
    st.altair_chart((no_treatment + bands).properties(height=380), width="stretch")
    st.caption(f"Each line shows the average prediction over a 30-minute band of treatment "
               f"time. Dashed line: no treatment ({none_pct:.0f}%). Thrombolysis is shown up "
               f"to 4.5 hours after onset and thrombectomy up to 12 hours.")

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

**Assumptions used on this page.** Thrombolysis is given {SCAN_TO_IVT} minutes after the
scan and thrombectomy {SCAN_TO_MT} minutes after the scan unless changed. Thrombectomy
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
