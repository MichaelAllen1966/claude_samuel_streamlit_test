"""Page: Pathway improvements.

Shows the simulated effect of changes to the emergency stroke pathway on the
use of thrombolysis and thrombectomy and on patient outcomes, for all stroke
teams combined or for one (anonymised) team. Methods follow the SAMueL-3
notebook 8_clinical_pathway_simulation/01_pathway_improvement.ipynb
(https://github.com/samuel-book/samuel-3), which replicates the SAMueL-2
hospital improvement model with outcomes from the stroke-outcome package.

Uses only aggregated files in streamlit_data/pathway/, made locally by
data_processing/make_pathway_results.py. The simulations are run there, not in
the app: they need patient-level data (for the benchmark decision model) and
take several minutes. No patient-level data is used here.

Outlying team parameters were pulled in to the 1.5 x IQR (Tukey) fences before
simulation. The page labels this wherever it applies: a summary at the top, a
note for a selected team that was affected, marked points on the parameter
plots, and a full table of every value changed.
"""

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

DATA_DIR = Path(__file__).resolve().parents[1] / "streamlit_data" / "pathway"
ALL_TEAMS = "All teams combined"   # Label used in the results files

# Colours: selected team, other teams, base scenario, changed scenarios
# (colour-blind-safe; red and grey as on the Descriptive statistics page)
RED, GREY = "#d62728", "#8c8c8c"
BASE_COLOUR, USE_COLOUR, OUTCOME_COLOUR = "#999999", "#0072B2", "#D55E00"

# Readable names for the single changes; combined scenarios are joined with
# " + " (scenario keys are joined with "+" in the model)
SCENARIO_PARTS = {
    "base": "Current practice", "speed": "Speed", "onset": "Onset known",
    "benchmark": "Benchmark decisions", "ambo": "Ambulance",
    "mt_rate": "Thrombectomy rate", "net_delay": "Net delay",
}

# Each model: its results file, metrics (label, number format), the metric
# for each chart, scenario descriptions and the parameters shown in the strip
# plots. Strip plot parameters map a column of the parameters file to the
# model parameter(s) whose adjustment it reflects, so pulled-in values can be
# marked.
MODELS = {
    "thrombolysis": {
        "tab": "Thrombolysis",
        "population": "admissions",
        "metrics": {
            "thrombolysis_pct": ("Thrombolysis (% of admissions)", ".1f"),
            "onset_to_needle_mins": ("Onset-to-thrombolysis (mean minutes)", ".0f"),
            "additional_mrs_0_1_per_1000":
                ("Additional patients with mRS 0-1 (per 1,000 admissions)", ".1f"),
            "mrs_reduction_per_1000": ("mRS points reduced (per 1,000 admissions)", ".1f"),
            "utility_gain_per_1000": ("Utility gain (per 1,000 admissions)", ".1f"),
        },
        "use_metric": "thrombolysis_pct",
        "outcome_metric": "additional_mrs_0_1_per_1000",
        "parameters": {
            "onset_known_pct": ("Onset time known (%)", ["onset_known"]),
            "arrival_within_4hrs_pct":
                ("Arrival within 4 hours of known onset (%)", ["known_arrival_within_4hrs"]),
            "onset_to_arrival_median":
                ("Onset-to-arrival, median (minutes)", ["onset_arrival_mins_mu"]),
            "scan_within_4hrs_pct":
                ("Scanned within 4 hours of arrival (%)", ["scan_within_4_hrs"]),
            "arrival_to_scan_median":
                ("Arrival-to-scan, median (minutes)", ["arrival_scan_arrival_mins_mu"]),
            "scan_to_thrombolysis_median":
                ("Scan-to-thrombolysis, median (minutes)", ["scan_needle_mins_mu"]),
            "thrombolysis_if_scanned_in_time_pct":
                ("Thrombolysis if scanned within 4 hours of onset (%)", ["eligible"]),
            "benchmark_ratio":
                ("Benchmark / observed thrombolysis ratio", ["benchmark_ratio"]),
        },
    },
    "thrombectomy": {
        "tab": "Thrombectomy (ischaemic stroke, NIHSS > 5)",
        "population": "patients with ischaemic stroke and NIHSS > 5",
        "metrics": {
            "thrombectomy_pct": ("Thrombectomy (% of patients)", ".1f"),
            "thrombolysis_pct": ("Thrombolysis (% of patients)", ".1f"),
            "onset_to_puncture_mins": ("Onset-to-puncture (mean minutes)", ".0f"),
            "additional_mrs_0_2_per_1000":
                ("Additional patients with mRS 0-2 (per 1,000 patients)", ".1f"),
            "mrs_reduction_per_1000": ("mRS points reduced (per 1,000 patients)", ".1f"),
            "utility_gain_per_1000": ("Utility gain (per 1,000 patients)", ".1f"),
        },
        "use_metric": "thrombectomy_pct",
        "outcome_metric": "additional_mrs_0_2_per_1000",
        "parameters": {
            "onset_known_pct": ("Onset time known (%)", ["p_known"]),
            "arrival_within_6hrs_pct":
                ("Arrival within 6 hours of known onset (%)", ["p_within_window"]),
            "thrombectomy_pct":
                ("Thrombectomy, arrivals within 6 hours (%)", ["p_mt"]),
            "thrombolysis_without_thrombectomy_pct":
                ("Thrombolysis without thrombectomy, arrivals within 6 hours (%)",
                 ["p_ivt_given_no_mt"]),
            # The net delay cap works by shifting arrival-to-puncture, so a capped
            # net delay also marks the arrival-to-puncture point
            "arrival_to_puncture_median":
                ("Arrival-to-puncture, median (minutes)", ["atp_mu", "net_delay"]),
            "net_delay": ("Net delay at IVT-only units (minutes)", ["net_delay"]),
        },
    },
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def files_version():
    """Modification times of the data files, passed to the cached loader so new
    results are picked up after the processing script is re-run."""
    return tuple(f.stat().st_mtime_ns for f in sorted(DATA_DIR.glob("*")))


@st.cache_data
def load_data(version):
    """Read the aggregated results, parameters, outlier report and settings."""
    data = {}
    for model in MODELS:
        data[f"{model}_results"] = pd.read_csv(DATA_DIR / f"{model}_results.csv")
        data[f"{model}_parameters"] = pd.read_csv(DATA_DIR / f"{model}_parameters.csv")
    data["adjustments"] = pd.read_csv(DATA_DIR / "outlier_adjustments.csv")
    data["info"] = json.loads((DATA_DIR / "pathway_info.json").read_text())
    return data


def scenario_label(scenario):
    """Readable scenario name, e.g. 'speed+onset' -> 'Speed + Onset known'."""
    return " + ".join(SCENARIO_PARTS[s] for s in scenario.split("+"))


# ---------------------------------------------------------------------------
# Charts and tables
# ---------------------------------------------------------------------------

def scenario_chart(results, metric, label, fmt, colour):
    """Bar chart of one metric by scenario, with 95% intervals across trials.

    Scenarios are listed down the y axis so their (sometimes long) combined
    names stay readable. Current practice is grey so changes stand out."""
    df = results[["scenario_label", f"{metric}_mean", f"{metric}_low_95",
                  f"{metric}_high_95"]].copy()
    df.columns = ["scenario", "mean", "low", "high"]
    df["is_base"] = df["scenario"] == SCENARIO_PARTS["base"]
    order = list(df["scenario"])
    y = alt.Y("scenario:N", sort=order, title=None)
    bars = alt.Chart(df).mark_bar().encode(
        y=y, x=alt.X("mean:Q", title=label),
        color=alt.condition("datum.is_base", alt.value(BASE_COLOUR), alt.value(colour)),
        tooltip=[alt.Tooltip("scenario:N", title="Scenario"),
                 alt.Tooltip("mean:Q", title="Mean", format=fmt),
                 alt.Tooltip("low:Q", title="95% interval, low", format=fmt),
                 alt.Tooltip("high:Q", title="95% interval, high", format=fmt)])
    errors = alt.Chart(df).mark_rule(color="black").encode(
        y=y, x="low:Q", x2="high:Q")
    return alt.layer(bars, errors).properties(height=32 * len(df) + 20)


def results_table(results, metrics):
    """Each metric as 'mean (95% interval)', and the change from current practice."""
    base = results[results["scenario"] == "base"].iloc[0]
    table = pd.DataFrame({"Scenario": results["scenario_label"]})
    for metric, (label, fmt) in metrics.items():
        f = "{:" + fmt + "}"
        mean = results[f"{metric}_mean"]
        table[label] = [
            "–" if pd.isna(m) else f"{f.format(m)} ({f.format(lo)} to {f.format(hi)})"
            for m, lo, hi in zip(mean, results[f"{metric}_low_95"],
                                 results[f"{metric}_high_95"])]
        table[f"Change: {label}"] = (mean - base[f"{metric}_mean"]).map(
            lambda v: "–" if pd.isna(v) else f"{v:+{fmt[1:]}}")
    return table


def strip_plots(params, adjustments, parameters, team):
    """One strip of all teams per parameter, as used in the model.

    Teams whose value was pulled in to the 1.5 x IQR fences are drawn as
    diamonds (with the original value in the tooltip), so the adjustment is
    visible on the plot itself. The selected team is red."""
    charts = []
    for col, (label, model_params) in parameters.items():
        df = params[["stroke_team", col]].dropna().rename(columns={col: "value"})
        # Original value(s) of any adjustment to the parameters behind this column
        adj = adjustments[adjustments["parameter"].isin(model_params)]
        original = (adj.assign(text=adj["label"] + ": " + adj["original"].round(1)
                               .astype(str) + " → " + adj["adjusted"].round(1).astype(str))
                    .groupby("stroke_team")["text"].agg("; ".join))
        df["pulled_in"] = df["stroke_team"].isin(original.index)
        # As object dtype: with no adjustments the mapped column is all-NaN float,
        # which pandas will not fill with text
        df["original"] = (df["stroke_team"].map(original).astype(object)
                          .fillna("Not adjusted"))
        df["Point"] = df["pulled_in"].map(
            {True: "Pulled in to 1.5 × IQR fence", False: "As estimated"})
        df["selected"] = df["stroke_team"] == team
        x = alt.X("value:Q", title=None, scale=alt.Scale(zero=False),
                  axis=alt.Axis(grid=False))
        # Random vertical jitter spreads out overlapping teams; y has no meaning
        y = alt.Y("jitter:Q", axis=None, scale=alt.Scale(domain=[-0.2, 1.2]))
        shape = alt.Shape("Point:N", scale=alt.Scale(
            domain=["As estimated", "Pulled in to 1.5 × IQR fence"],
            range=["circle", "diamond"]), legend=alt.Legend(orient="bottom", title=None))
        tooltip = [alt.Tooltip("stroke_team:N", title="Team"),
                   alt.Tooltip("value:Q", title="Value used in model", format=".1f"),
                   alt.Tooltip("original:N", title="Pulled in (original → used)")]
        base = alt.Chart(df).transform_calculate(jitter="random()")
        others = base.transform_filter("!datum.selected").mark_point(
            filled=True, size=40, color=GREY, opacity=0.6).encode(
            x=x, y=y, shape=shape, tooltip=tooltip)
        chosen = base.transform_filter("datum.selected").mark_point(
            filled=True, size=160, color=RED, opacity=1, stroke="white",
            strokeWidth=1).encode(x=x, y=y, shape=shape, tooltip=tooltip)
        charts.append(alt.layer(others, chosen).properties(
            width=760, height=60,
            title=alt.TitleParams(label, anchor="start", fontSize=13)))
    # Stacked strips, each with its own x scale; one shared shape legend
    return alt.vconcat(*charts, spacing=18).resolve_scale(x="independent")


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

data = load_data(files_version())
info = data["info"]
adjustments = data["adjustments"]
k = info["iqr_multiplier"]
tl, mt = info["thrombolysis"], info["thrombectomy"]

teams = sorted(data["thrombolysis_parameters"]["stroke_team"])
with st.sidebar:
    st.header("Settings")
    team = st.selectbox(
        "Stroke team", [ALL_TEAMS] + teams, key="pi_team",
        help="Results for all teams combined, or for one team. Team names are "
             "anonymised (the same codes as on the Thrombolysis decisions page).")

# Shown first, above the title, so no result on this page is read as final
st.warning(
    "**Experimental - under development.** This page and its results may "
    "change and have not yet been reviewed.", icon=":material/science:")
st.title("Pathway improvements")
st.markdown(
    "What would happen to the use of thrombolysis and thrombectomy, and to "
    "patients' outcomes, if the emergency stroke pathway changed? Each stroke "
    "team's current pathway is estimated from audit data and simulated; the "
    "simulation is then re-run with changes to the pathway, alone and combined. "
    "Choose all teams combined or a single team in the sidebar."
)

with st.expander("How the model works"):
    years = info["years"]
    st.markdown(
        f"""
**Data.** {info['admissions']:,} admissions arriving by ambulance at
{info['stroke_teams']} stroke teams in England and Wales, {years[0]} to
{years[-1]} (Sentinel Stroke National Audit Programme), at teams with at least
{info['min_admissions']} such admissions.

**Thrombolysis model.** For each team, patients pass through the pathway:
onset time known; arrival within 4 hours of onset; scan within 4 hours of
arrival; thrombolysis decision for those scanned in time; and treatment by
{tl['allowed_onset_to_needle'] / 60:g} hours after onset. Each team's
proportions and process times (log-normal distributions) come from its own
patients. Scenarios:

- **Speed:** arrival-to-scan and scan-to-thrombolysis both
  {tl['speed_target_mins']} minutes, with {tl['speed_scan_within_4hrs_pct']:.0f}%
  of patients scanned within 4 hours of arrival.
- **Onset known:** proportion of patients with a known onset time raised to
  {tl['onset_known_target_pct']:.1f}% (the upper quartile of teams), if lower.
- **Benchmark decisions:** thrombolysis decisions made as the
  {tl['benchmark_teams']} *benchmark* teams would make them. A machine learning
  model (XGBoost; {tl['benchmark_patients']:,} patients arriving within 4 hours
  of known onset; cross-validated ROC AUC {tl['cv_auc_mean']:.3f}) predicts
  each team's decisions; the benchmark teams are those with the greatest
  predicted willingness to thrombolyse, and each team's rate is scaled by the
  ratio of the benchmark teams' majority decision to its own. This model is
  fitted to ambulance arrivals only, so its benchmark teams can differ from
  those on the Thrombolysis decisions page.
- **Ambulance:** median onset-to-arrival {tl['ambo_saving_mins']} minutes shorter.

**Thrombectomy model.** Patients with ischaemic stroke and NIHSS > 5
({mt['patients']:,} patients; {mt['eligible']:,} arriving within
{mt['arrival_window_mins'] // 60} hours of known onset, who are the only ones
who can be treated in the model), counted at the team they first arrived at.
{mt['mt_centres']} teams are thrombectomy centres and {mt['ivt_only_units']}
are IVT-only units. {mt['ivt_given_mt_pct']:.0f}% of thrombectomy patients are
assumed to also receive thrombolysis. Scenarios:

- **Onset known:** proportion with known onset raised to
  {mt['onset_known_target_pct']:.1f}% (upper quartile of teams), if lower.
- **Thrombectomy rate:** raised to the rate at thrombectomy centres
  ({mt['mt_rate_mt_centres_pct']:.1f}% of arrivals within 6 hours), if lower.
- **Net delay:** the extra delay to thrombectomy for patients first seen at an
  IVT-only unit, beyond the journey itself (median arrival-to-puncture at the
  unit, minus that at thrombectomy centres, minus the expected road transfer
  time), reduced to {mt['net_delay_target_mins']:.0f} minutes (lower quartile
  of IVT-only units), if higher. The pooled net delay is
  {mt['net_delay_pooled_mins']:.0f} minutes.

**Outcomes** come from the *stroke-outcome* model, which gives each treated
patient's chance of each modified Rankin Scale (mRS) score from the time to
treatment and whether they have a large vessel occlusion (LVO). Results are
the change compared with no treatment, per 1,000 patients: additional patients
with mRS 0-1 (thrombolysis) or mRS 0-2 (thrombectomy), total mRS points
reduced, and utility gained.

**Uncertainty.** Each team is simulated {info['trials']} times per scenario,
with the same random numbers in every scenario so that differences between
scenarios are not due to chance draws. The 95% intervals show this simulation
variation only, not uncertainty in the input data or the models.

Methods follow the SAMueL-3 analysis
([pathway simulation notebook](https://github.com/samuel-book/samuel-3/tree/main/8_clinical_pathway_simulation)).
"""
    )

# --- Outlier label: shown before any results, as it affects them all ---------
st.info(
    f"**Outlying values pulled in.** Before simulation, each team parameter was "
    f"limited to the range lower quartile − {k} × IQR to upper quartile + {k} × IQR "
    f"across teams (Tukey fences), so a few extreme values (often from small "
    f"numbers or recording issues) do not dominate the results. "
    f"Thrombolysis model: {tl['values_pulled_in']} values at {tl['teams_pulled_in']} "
    f"teams. Thrombectomy model: {mt['values_pulled_in']} values at "
    f"{mt['teams_pulled_in']} teams. Pulled-in values are shown as ◆ on the "
    f"parameter plots and listed in full under each tab.",
    icon=":material/info:")

tabs = st.tabs([m["tab"] for m in MODELS.values()])
for tab, (model, spec) in zip(tabs, MODELS.items()):
    with tab:
        results = data[f"{model}_results"]
        results = results[results["stroke_team"] == team].copy()
        results["scenario_label"] = results["scenario"].map(scenario_label)
        model_adj = adjustments[adjustments["model"] == model]
        team_adj = model_adj[model_adj["stroke_team"] == team]

        where = "all teams combined" if team == ALL_TEAMS else f"team {team}"
        st.header(f"Results for {where}")

        # Label results for a team that was affected by the outlier step
        if not team_adj.empty:
            st.warning(
                f"**Team {team}: {len(team_adj)} value(s) pulled in to the "
                f"{k} × IQR fences** before simulation. Results for this team use "
                f"the adjusted values:", icon=":material/tune:")
            st.dataframe(
                team_adj[["label", "original", "adjusted", "unit"]].rename(columns={
                    "label": "Parameter", "original": "Original",
                    "adjusted": "Used in model", "unit": "Unit"}).round(2),
                hide_index=True, width="stretch")

        metrics = spec["metrics"]
        c1, c2 = st.columns(2)
        for column, metric, colour in [(c1, spec["use_metric"], USE_COLOUR),
                                       (c2, spec["outcome_metric"], OUTCOME_COLOUR)]:
            label, fmt = metrics[metric]
            column.altair_chart(scenario_chart(results, metric, label, fmt, colour),
                                width="stretch")
        st.caption(
            f"Bars are means of {info['trials']} simulation runs; lines show the "
            f"95% interval across runs (simulation variation only). Outcomes are "
            f"compared with no treatment, per 1,000 {spec['population']}.")

        st.subheader("All results")
        st.dataframe(results_table(results, metrics), hide_index=True,
                     width="stretch")
        st.download_button(
            "Download results (.csv)",
            results.drop(columns="scenario_label").to_csv(index=False).encode("utf-8"),
            file_name=f"pathway_{model}_{team.replace(' ', '_')}.csv",
            mime="text/csv", key=f"download_{model}")

        st.subheader("Team pathway parameters")
        st.markdown(
            "Each dot is a stroke team, showing the value used in the model. "
            + ("The selected team is :red[red]. " if team != ALL_TEAMS else "")
            + f"◆ = pulled in to the {k} × IQR fence (hover to see the original value)."
        )
        if model == "thrombectomy":
            st.caption(
                "Thrombectomy rates and arrival-to-puncture times differ by design "
                "between thrombectomy centres and IVT-only units, so their fences "
                "were set within each group. Pooled values used for teams with too "
                "few patients for their own estimate were not adjusted.")
        st.altair_chart(strip_plots(data[f"{model}_parameters"], model_adj,
                                    spec["parameters"], team))

        with st.expander(f"All values pulled in ({len(model_adj)})"):
            st.markdown(
                "Spread (log SD) values describe how variable a team's times are; "
                "they are not shown on the plots above.")
            st.dataframe(
                model_adj[["stroke_team", "label", "original", "adjusted",
                           "low_fence", "high_fence", "unit"]].rename(columns={
                    "stroke_team": "Team", "label": "Parameter",
                    "original": "Original", "adjusted": "Used in model",
                    "low_fence": "Lower fence", "high_fence": "Upper fence",
                    "unit": "Unit"}).round(2),
                hide_index=True, width="stretch")
