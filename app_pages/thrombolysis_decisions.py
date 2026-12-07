"""Page 2: Thrombolysis decisions.

For a patient whose details are set in the sidebar, shows how likely each
stroke team would be to give thrombolysis, and the predicted discharge outcome
with and without thrombolysis. Modelled on the SAMueL-2 app's Thrombolysis
decisions page (https://github.com/samuel-book/streamlit_combo_stroke).

Uses only model files and aggregated tables in streamlit_data/thrombolysis/,
made by notebooks/01_thrombolysis_model.ipynb (thrombolysis decisions model,
benchmark teams, patient prototypes) and notebooks/02_outcome_model.ipynb
(discharge outcome model). No patient-level data is used.
"""

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

from app_utils.plain_english import show_summary
from app_utils.prototypes import DEFAULT_PROTOTYPE, display_name, rename_prototypes

DATA_DIR = Path(__file__).resolve().parents[1] / "streamlit_data" / "thrombolysis"

# Colours (colour-blind-safe): highlighted team, benchmark team, other team
RED, BLUE, GREY = "#d62728", "#1f77b4", "#8c8c8c"
# Outcome groups: independent, dependent, dead (Okabe-Ito palette)
OUTCOME_COLOURS = ["#009E73", "#E69F00", "#555555"]
OUTCOME_SHORT = ["Independent (mRS 0-2)", "Dependent (mRS 3-5)", "Dead (mRS 6)"]

MRS_LABELS = {0: "0: no symptoms", 1: "1: no significant disability",
              2: "2: slight disability", 3: "3: moderate disability",
              4: "4: moderately severe disability", 5: "5: severe disability"}
AGE_BANDS = [37.5, 42.5, 47.5, 52.5, 57.5, 62.5, 67.5, 72.5, 77.5, 82.5, 87.5, 92.5]
FOUR_HOURS = 240  # minutes; the model was trained on onset-to-scan of 4 hours or less


# ---------------------------------------------------------------------------
# Models and data
# ---------------------------------------------------------------------------

def model_files_version():
    """Modification times of the model files. Passed to the cached loader, so the
    model is reloaded whenever the files change: st.cache_resource would otherwise
    keep serving the old model after a retrained one is deployed."""
    return tuple((DATA_DIR / name).stat().st_mtime_ns for name in (
        "thrombolysis_model.json", "thrombolysis_model_info.json",
        "outcome_model.json", "outcome_model_info.json"))


@st.cache_resource
def load_models(files_version):
    """Load both models and their information files once per server and model
    version, as they are read-only and shared by every user."""
    thrombolysis_model = xgb.Booster()
    thrombolysis_model.load_model(str(DATA_DIR / "thrombolysis_model.json"))
    outcome_model = xgb.Booster()
    outcome_model.load_model(str(DATA_DIR / "outcome_model.json"))
    with open(DATA_DIR / "thrombolysis_model_info.json") as f:
        thrombolysis_info = json.load(f)
    with open(DATA_DIR / "outcome_model_info.json") as f:
        outcome_info = json.load(f)
    return thrombolysis_model, thrombolysis_info, outcome_model, outcome_info


@st.cache_data
def load_prototype_probabilities():
    """Each team's predicted probability of thrombolysis for each prototype
    (precomputed in notebook 01, so the chart does not refit anything)."""
    return (pd.read_csv(DATA_DIR / "prototype_probabilities.csv", index_col="stroke_team")
            .rename(columns=display_name))   # App names for prototypes


def team_probabilities(model, info, patient):
    """Probability of thrombolysis for one patient at every stroke team.

    The model's inputs are the patient characteristics plus one 0/1 column per
    team, so we repeat the same patient once per team and switch on that
    team's column. Differences between the results are then due only to the
    team, which is what lets us compare teams' decisions for the same patient.
    """
    teams = info["teams"]
    X = pd.DataFrame(0.0, index=range(len(teams)), columns=info["columns"])
    for feature in info["patient_features"]:
        X[feature] = float(patient[feature])
    X[[f"team_{t}" for t in teams]] = np.eye(len(teams))
    return pd.Series(model.predict(xgb.DMatrix(X)), index=teams)


def outcome_probabilities(model, info, patient, treated):
    """Predicted probability of each discharge outcome group for one patient,
    without thrombolysis or with thrombolysis at onset-to-scan time plus the
    assumed scan-to-thrombolysis time (15 minutes, as in the SAMueL-2 app)."""
    row = {f: float(patient[f]) for f in info["features"] if f in patient}
    row["thrombolysis"] = 1.0 if treated else 0.0
    row["onset_to_thrombolysis_time"] = (
        patient["onset_to_arrival_time"] + patient["arrival_to_scan_time"]
        + info["scan_to_thrombolysis_assumed_minutes"]) if treated else np.nan
    X = pd.DataFrame([row])[info["features"]]   # Same column order as training
    return model.predict(xgb.DMatrix(X))[0]


def age_label(age):
    """Ages are recorded as 5-year band mid-points; show the band itself."""
    return "90 or over" if age >= 90 else f"{int(age - 2.5)} to {int(age + 1.5)}"


# ---------------------------------------------------------------------------
# Selecting teams by clicking the bar chart
# ---------------------------------------------------------------------------

def toggle_team_from_chart(chart_key):
    """Add or remove a clicked team from the highlighted teams, then reset the
    chart so the next click is a fresh selection (as for the map on the
    Descriptive statistics page)."""
    state = st.session_state.get(chart_key)
    if state is not None:
        highlighted = list(st.session_state["td_highlight"])
        for point in state["selection"].get("team_click", []):
            team = point.get("team")
            if team in highlighted:
                highlighted.remove(team)
            elif team is not None:
                highlighted.append(team)
        st.session_state["td_highlight"] = highlighted
    st.session_state["td_chart_version"] += 1


def highlight_teams(teams):
    """Replace the highlighted teams with a whole group in one click, as picking
    dozens of teams one by one is impractical. The chart is reset so a stale
    click selection is not applied on top."""
    st.session_state["td_highlight"] = sorted(teams)
    st.session_state["td_chart_version"] += 1


# More highlighted teams than this are summarised in a table instead of one line
# each, and drawn without a per-team marker legend, to keep the page readable
MAX_LISTED_TEAMS = 10

# ---------------------------------------------------------------------------
# Sidebar: patient details
# ---------------------------------------------------------------------------

thrombolysis_model, t_info, outcome_model, o_info = load_models(model_files_version())
prototype_probs = load_prototype_probabilities()
PROTOTYPES = rename_prototypes(t_info["prototypes"])
TEAMS = t_info["teams"]
BENCHMARK = set(t_info["benchmark_teams"])
THRESHOLD = t_info["decision_threshold"]

# Toggles need True/False; the prototypes store 0/1
TOGGLES = ["precise_onset_known", "onset_during_sleep", "afib_anticoagulant", "diabetes"]


def set_patient(prototype):
    """Set every patient-detail widget to the values of a prototype."""
    for feature, value in PROTOTYPES[prototype].items():
        st.session_state[f"td_{feature}"] = bool(value) if feature in TOGGLES else value


def load_prototype():
    """Callback for the prototype selector."""
    set_patient(st.session_state["td_prototype"])


# First visit: start from the highly thrombolysable patient, with no teams highlighted
if st.session_state.get("td_prototype") not in PROTOTYPES:   # Also catches renamed prototypes
    st.session_state["td_prototype"] = DEFAULT_PROTOTYPE
    set_patient(DEFAULT_PROTOTYPE)
st.session_state.setdefault("td_highlight", [])
# Drop highlighted teams that are not in the current model (e.g. after retraining),
# otherwise the team selector would fail
st.session_state["td_highlight"] = [t for t in st.session_state["td_highlight"] if t in TEAMS]
st.session_state.setdefault("td_chart_version", 0)

with st.sidebar:
    st.header("Patient details")
    st.selectbox("Start from a patient prototype", list(PROTOTYPES), key="td_prototype",
                 on_change=load_prototype,
                 help="Sets all the details below; you can then change any of them.")
    st.slider("Onset to arrival (minutes)", 0, FOUR_HOURS, step=5,
              key="td_onset_to_arrival_time")
    st.slider("Arrival to scan (minutes)", 0, FOUR_HOURS, step=5,
              key="td_arrival_to_scan_time")
    st.slider("Stroke severity (NIHSS, 0-42)", 0, 42, key="td_stroke_severity")
    st.selectbox("Disability before the stroke (mRS)", list(MRS_LABELS),
                 format_func=MRS_LABELS.get, key="td_prior_disability")
    st.selectbox("Age (years)", AGE_BANDS, format_func=age_label, key="td_age")
    st.toggle("Onset time known precisely", key="td_precise_onset_known",
              help="Off: the onset time is a best estimate.")
    st.toggle("Stroke began during sleep", key="td_onset_during_sleep")
    st.toggle("Atrial fibrillation, taking anticoagulants", key="td_afib_anticoagulant")
    # Diabetes is an input to both models, so it changes the predicted decisions and outcomes.
    # The prototypes have no diabetes (it was not a SAMueL-2 prototype characteristic),
    # so the user switches it on to see its effect for any prototype.
    st.toggle("Diabetes", key="td_diabetes",
              help="Diabetes recorded before this admission.")

# A setting missing from session state falls back to the default prototype
_default = PROTOTYPES[DEFAULT_PROTOTYPE]
patient = {f: float(st.session_state.get(f"td_{f}", _default.get(f, 0)))
           for f in t_info["patient_features"]}
onset_to_scan = patient["onset_to_arrival_time"] + patient["arrival_to_scan_time"]

# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

st.title("Thrombolysis decisions")
# Plain English summary first; it replaces the page's own introduction and
# caution, which said the same
show_summary("thrombolysis_decisions")
st.markdown(
    "**How to use this page.** 1) In the sidebar, choose a patient prototype or set "
    "the patient's details. 2) See how many teams would give thrombolysis to this "
    "patient, and how likely each team is to do so. 3) See the patient's likely "
    "outcome at discharge with and without thrombolysis. If teams differ widely for "
    "the same patient, the difference is in decision-making, not in the patient."
)

with st.expander("Data used to make the model"):
    years = t_info["cohort_years"]
    st.markdown(
        f"""
- **{t_info['cohort_admissions']:,} stroke admissions** in England and Wales,
  {years[0]} to {years[1]} (Sentinel Stroke National Audit Programme), from
  {len(TEAMS)} stroke teams. Team names are anonymised.
- Patients with an ischaemic stroke (infarction) only, a known onset time,
  and a brain scan within 4 hours of onset. Predictions do not apply to
  haemorrhagic stroke, for which thrombolysis is not used.
- The model uses {len(t_info['patient_features'])} patient details (those in the sidebar) and the stroke team.

| Probability of thrombolysis | Decision |
|---|---|
| At least {THRESHOLD:.0%} | ✔️ would thrombolyse |
| Below {THRESHOLD:.0%} | ❌ would not thrombolyse |

**Benchmark teams** are the {len(BENCHMARK)} teams most likely to give
thrombolysis when every team sees the same set of patients. The **benchmark
decision** is the decision made by most benchmark teams.
"""
    )

if onset_to_scan > FOUR_HOURS:
    st.warning(
        f"Onset to scan is {onset_to_scan:.0f} minutes. The model was trained on "
        f"patients scanned within {FOUR_HOURS} minutes of onset, so predictions "
        f"for this patient are less reliable.", icon=":material/warning:")

# --- Results for this patient --------------------------------------------------
probs = team_probabilities(thrombolysis_model, t_info, patient)
yes = probs >= THRESHOLD
is_bench = probs.index.isin(BENCHMARK)
bench_yes = int(yes[is_bench].sum())
# Benchmark decision: the option chosen by most benchmark teams
bench_decision = bench_yes > len(BENCHMARK) / 2

st.header("Results for this patient")
c1, c2, c3 = st.columns(3)
c1.metric("All teams that would thrombolyse", f"{int(yes.sum())} of {len(TEAMS)}")
c2.metric("Benchmark teams", f"{bench_yes} of {len(BENCHMARK)}")
c3.metric("Other teams", f"{int(yes[~is_bench].sum())} of {int((~is_bench).sum())}")
st.caption(f"A team 'would thrombolyse' if the model gives a probability of at "
           f"least {THRESHOLD:.0%}.")
st.markdown(
    f"**Benchmark decision:** {'✔️ would thrombolyse' if bench_decision else '❌ would not thrombolyse'}. "
    f"Mean probability of thrombolysis: {probs.mean():.0%} across all teams, "
    f"{probs[is_bench].mean():.0%} across benchmark teams."
)

# --- How likely is thrombolysis at each team? ---------------------------------
st.header("How likely is thrombolysis for each team?")
st.markdown(
    "Each bar is one stroke team, ranked from most to least likely to give "
    "thrombolysis to this patient. Benchmark teams (★) are the teams most willing "
    "to use thrombolysis overall. The gap between the tallest and shortest bars "
    "shows how much teams differ for the same patient."
)
st.multiselect(
    "Teams to highlight: choose from the list, or click bars on the chart",
    sorted(TEAMS), key="td_highlight",
    format_func=lambda t: f"{t} ★" if t in BENCHMARK else t)
b1, b2, b3, b4 = st.columns(4)
b1.button("All teams", on_click=highlight_teams, args=(TEAMS,), width="stretch")
b2.button("Benchmark teams ★", on_click=highlight_teams, args=(BENCHMARK,),
          width="stretch")
b3.button("Non-benchmark teams", on_click=highlight_teams,
          args=([t for t in TEAMS if t not in BENCHMARK],), width="stretch")
b4.button("Clear", on_click=highlight_teams, args=([],), width="stretch")
highlighted = st.session_state["td_highlight"]

if len(highlighted) <= MAX_LISTED_TEAMS:
    for team in highlighted:
        p = probs[team]
        star = " ★ (benchmark team)" if team in BENCHMARK else ""
        verdict = "✔️ would thrombolyse" if p >= THRESHOLD else "❌ would not thrombolyse"
        st.markdown(f"**Team {team}**{star}: {p:.1%} chance, {verdict}")
else:
    # Many teams: one summary line, with the detail in a table on request
    n_yes = int((probs[highlighted] >= THRESHOLD).sum())
    st.markdown(f"**{len(highlighted)} teams highlighted:** {n_yes} would thrombolyse "
                f"this patient.")
    with st.expander("Show highlighted teams"):
        detail = pd.DataFrame({
            "Team": highlighted,
            "Benchmark team": ["★" if t in BENCHMARK else "" for t in highlighted],
            "Probability (%)": (100 * probs[highlighted]).round(1).values,
            "Would thrombolyse": ["✔️" if probs[t] >= THRESHOLD else "❌"
                                  for t in highlighted]})
        st.dataframe(detail.sort_values("Probability (%)", ascending=False),
                     hide_index=True, width="stretch")

ranked = probs.sort_values(ascending=False).rename("probability").reset_index()
ranked.columns = ["team", "probability"]
ranked["rank"] = np.arange(1, len(ranked) + 1)
ranked["percent"] = 100 * ranked["probability"]
ranked["label"] = [f"{t} ★" if t in BENCHMARK else t for t in ranked["team"]]
ranked["Team type"] = [
    "Highlighted team" if t in highlighted
    else "Benchmark team ★" if t in BENCHMARK else "Other team"
    for t in ranked["team"]
]
click = alt.selection_point(name="team_click", fields=["team"], on="click")
bars = alt.Chart(ranked).mark_bar().encode(
    x=alt.X("rank:O", title=f"Stroke teams, ranked by probability (1 to {len(TEAMS)})",
            axis=alt.Axis(labels=False, ticks=False)),
    y=alt.Y("percent:Q", title="Probability of thrombolysis (%)",
            scale=alt.Scale(domain=[0, 100])),
    color=alt.Color("Team type:N",
                    scale=alt.Scale(domain=["Highlighted team", "Benchmark team ★", "Other team"],
                                    range=[RED, BLUE, GREY]),
                    legend=alt.Legend(orient="bottom", title=None)),
    tooltip=[alt.Tooltip("label:N", title="Team"),
             alt.Tooltip("percent:Q", title="Probability (%)", format=".1f"),
             alt.Tooltip("rank:O", title="Rank")],
).add_params(click)
threshold_line = alt.Chart(pd.DataFrame({"y": [100 * THRESHOLD]})).mark_rule(
    color="black", strokeDash=[4, 3]).encode(y="y:Q")
chart_key = f"td_bar_{st.session_state['td_chart_version']}"
st.altair_chart(alt.layer(bars, threshold_line), width="stretch", key=chart_key,
                on_select=lambda: toggle_team_from_chart(chart_key))
st.caption(f"Dashed line: {THRESHOLD:.0%} decision threshold. Hover over a bar to see "
           f"the team; click a bar to highlight or un-highlight it.")

# --- Patient prototypes ---------------------------------------------------------
st.header("Results for patient prototypes")
st.markdown(
    "Patient prototypes are variations on the ideal candidate for thrombolysis: a "
    "patient who arrives quickly, has a moderately severe stroke, no prior "
    "disability, a precisely known onset time, no diabetes, and is under 80. The bars show the "
    "mean probability across benchmark teams; dots show highlighted teams."
)
proto = prototype_probs.copy()
proto.insert(0, "This patient", probs)   # Current sidebar patient first
order = list(proto.columns)
bench_mean = pd.DataFrame({"prototype": order,
                           "percent": 100 * proto.loc[sorted(BENCHMARK)].mean().values})
proto_bars = alt.Chart(bench_mean).mark_bar(color=BLUE, opacity=0.6).encode(
    y=alt.Y("prototype:N", sort=order, title=None, axis=alt.Axis(labelLimit=320)),
    x=alt.X("percent:Q", title="Probability of thrombolysis (%)",
            scale=alt.Scale(domain=[0, 100])),
    tooltip=[alt.Tooltip("prototype:N", title="Prototype"),
             alt.Tooltip("percent:Q", title="Benchmark mean (%)", format=".1f")],
)
layers = [proto_bars,
          alt.Chart(pd.DataFrame({"x": [100 * THRESHOLD]})).mark_rule(
              color="black", strokeDash=[4, 3]).encode(x="x:Q")]
if highlighted:
    team_points = (proto.loc[highlighted].T.reset_index()
                   .melt(id_vars="index", var_name="team", value_name="probability")
                   .rename(columns={"index": "prototype"}))
    team_points["percent"] = 100 * team_points["probability"]
    # A marker per team is only readable for a few teams; with many, all are
    # drawn the same and the tooltip names the team
    shape = (alt.Shape("team:N", legend=alt.Legend(orient="bottom", title="Highlighted team"))
             if len(highlighted) <= MAX_LISTED_TEAMS else alt.value("circle"))
    layers.append(alt.Chart(team_points).mark_point(filled=True, size=90, color=RED).encode(
        y=alt.Y("prototype:N", sort=order), x="percent:Q",
        shape=shape,
        tooltip=[alt.Tooltip("team:N", title="Team"),
                 alt.Tooltip("prototype:N", title="Prototype"),
                 alt.Tooltip("percent:Q", title="Probability (%)", format=".1f")]))
# A fixed height per row (Step) keeps every prototype label readable
st.altair_chart(alt.layer(*layers).properties(height=alt.Step(26)), width="stretch")
st.caption("Bars: mean across benchmark teams. Dashed line: decision threshold.")

# --- Patient outcomes -------------------------------------------------------------
st.header("What would the patient outcomes likely be?")
st.markdown(
    "A second model predicts this patient's outcome at discharge, with and without "
    "thrombolysis, from their details and the time to treatment. The difference "
    "between the two bars is the likely benefit of thrombolysis for a patient like "
    "this. It is estimated from audit data, so it shows an association, not a "
    "proven effect."
)
treat_time = onset_to_scan + o_info["scan_to_thrombolysis_assumed_minutes"]
p_untreated = outcome_probabilities(outcome_model, o_info, patient, treated=False)
p_treated = outcome_probabilities(outcome_model, o_info, patient, treated=True)
# Outcome without thrombolysis, and if thrombolysis is given
rows = {"No thrombolysis": p_untreated,
        f"Thrombolysis at {treat_time:.0f} minutes": p_treated}
outcomes = (pd.DataFrame(rows, index=OUTCOME_SHORT).T.reset_index()
            .melt(id_vars="index", var_name="outcome", value_name="probability")
            .rename(columns={"index": "scenario"}))
outcomes["percent"] = 100 * outcomes["probability"]
outcome_chart = alt.Chart(outcomes).mark_bar().encode(
    y=alt.Y("scenario:N", sort=list(rows), title=None, axis=alt.Axis(labelLimit=320)),
    x=alt.X("percent:Q", stack="zero", title="Probability of outcome at discharge (%)",
            scale=alt.Scale(domain=[0, 100])),
    color=alt.Color("outcome:N", sort=OUTCOME_SHORT,
                    scale=alt.Scale(domain=OUTCOME_SHORT, range=OUTCOME_COLOURS),
                    legend=alt.Legend(orient="bottom", title=None)),
    order=alt.Order("outcome_order:Q"),
    tooltip=[alt.Tooltip("scenario:N", title="Scenario"),
             alt.Tooltip("outcome:N", title="Outcome"),
             alt.Tooltip("percent:Q", title="Probability (%)", format=".1f")],
).transform_calculate(
    # Keep independent, dependent, dead in that order within each bar
    outcome_order=f"indexof({json.dumps(OUTCOME_SHORT)}, datum.outcome)"
).properties(height=alt.Step(40))   # Fixed height per row, so labels are readable
st.altair_chart(outcome_chart, width="stretch")
scan_to_needle = o_info["scan_to_thrombolysis_assumed_minutes"]
st.markdown(
    f"Independent at discharge: **{p_untreated[0]:.0%}** without thrombolysis and "
    f"**{p_treated[0]:.0%}** if thrombolysis is given. "
    f"Death: {p_untreated[2]:.0%} and {p_treated[2]:.0%}."
)
st.caption(
    f"It is assumed that thrombolysis is given {scan_to_needle} minutes after the "
    f"scan: {treat_time:.0f} minutes after stroke onset for this patient."
)

# --- About the models ---------------------------------------------------------------
with st.expander("About the models"):
    tp = t_info["cross_validated_performance"]
    op = o_info["cross_validated_performance"]
    st.markdown(
        f"""
**Thrombolysis decisions model** (XGBoost; 5-fold cross-validation):
- Discrimination (AUC): {tp['auc']:.3f} (95% CI {tp['auc_ci'][0]:.3f} to {tp['auc_ci'][1]:.3f}).
- Calibration slope {tp['calibration_slope']:.2f} (ideal 1).
- Reproduces each team's own thrombolysis rate to within {tp['team_mae_pct_points']:.1f}
  percentage points on average.

**Outcome model** (XGBoost; {o_info['cohort_admissions']:,} admissions; 5-fold cross-validation):
- Discrimination (AUC): independent {op['auc_0']:.3f}, dependent {op['auc_1']:.3f}, dead {op['auc_2']:.3f}.

**Limitations**
- The thrombolysis model describes what teams *did* in {t_info['cohort_years'][0]} to
  {t_info['cohort_years'][1]}, not what they *should* do.
- Teams' decisions may depend on information not in the model, such as
  contraindications, imaging findings or patient wishes.
- Discharge disability is an early outcome, not the 90-day outcome used in trials.
"""
    )
