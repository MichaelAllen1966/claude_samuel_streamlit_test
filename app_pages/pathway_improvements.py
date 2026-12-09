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

from app_utils.plain_english import show_summary

DATA_DIR = Path(__file__).resolve().parents[1] / "streamlit_data" / "pathway"
ALL_TEAMS = "All teams combined"   # Label used in the results files

# Colours: selected team, base scenario, changed scenarios (colour-blind-safe;
# red for selected teams, as on the Descriptive statistics page)
RED = "#d62728"
BASE_COLOUR, USE_COLOUR, OUTCOME_COLOUR = "#999999", "#0072B2", "#D55E00"
COMPARE_COLOUR = "#CC79A7"
# Team type on the parameter plots (Okabe-Ito blue and orange; red is kept
# for the selected team)
MT_TYPE, IVT_TYPE = "Thrombectomy centre", "IVT-only unit"
TYPE_COLOURS = {MT_TYPE: "#0072B2", IVT_TYPE: "#E69F00"}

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
        "population": "ambulance admissions",
        "metrics": {
            "thrombolysis_pct": ("Thrombolysis (% of ambulance admissions)", ".1f"),
            "onset_to_needle_mins": ("Onset-to-thrombolysis (mean minutes)", ".0f"),
            "additional_mrs_0_1_per_1000":
                ("Additional patients with mRS 0-1 (per 1,000 ambulance admissions)", ".1f"),
            "mrs_reduction_per_1000": ("mRS points reduced (per 1,000 ambulance admissions)", ".1f"),
            "utility_gain_per_1000": ("Utility gain (per 1,000 ambulance admissions)", ".1f"),
        },
        "use_metric": "thrombolysis_pct",
        "outcome_metric": "additional_mrs_0_1_per_1000",
        "use_change_label": "Change in thrombolysis (% points)",
        "outcome_change_label": "Change in additional mRS 0-1 (per 1,000)",
        "parameters": {
            # Not a model parameter (never adjusted): shows how much of each
            # team's work the ambulance-only model covers
            "ambulance_pct": ("Arrived by ambulance (% of all admissions)", []),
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
        "population": "ambulance patients with ischaemic stroke and NIHSS > 5",
        "metrics": {
            "thrombectomy_pct": ("Thrombectomy (% of ischaemic stroke patients with NIHSS > 5)", ".1f"),
            "thrombolysis_pct": ("Thrombolysis (% of patients)", ".1f"),
            "onset_to_puncture_mins": ("Onset-to-puncture (mean minutes)", ".0f"),
            "additional_mrs_0_2_per_1000":
                ("Additional patients with mRS 0-2 (per 1,000 ischaemic stroke patients with NIHSS > 5)", ".1f"),
            "mrs_reduction_per_1000": ("mRS points reduced (per 1,000 patients)",".1f"),
            "utility_gain_per_1000": ("Utility gain (per 1,000 patients)", ".1f"),
        },
        "use_metric": "thrombectomy_pct",
        "outcome_metric": "additional_mrs_0_2_per_1000",
        "use_change_label": "Change in thrombectomy (% points)",
        "outcome_change_label": "Change in additional mRS 0-2 (per 1,000)",
        "parameters": {
            # Not a model parameter (never adjusted): shown so teams' different
            # shares of patients who could need thrombectomy are visible
            "ischaemic_nihss_gt5_pct":
                ("Ischaemic stroke with NIHSS > 5 (% of ambulance admissions)", []),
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

def scenario_chart(results, metric, label, fmt, colour, compare=None,
                   heading=None, starred=None):
    """Bar chart of one metric by scenario, with 95% intervals across trials.

    Scenarios are listed down the y axis so their (sometimes long) combined
    names stay readable. Current practice is grey so changes stand out. Each
    bar is labelled with its value and, for changed scenarios, the change from
    current practice (as in the SAMueL-2 app), and a dashed line marks current
    practice, so the gain from each change can be read without the table.

    compare: optional results for all teams combined. When a team or group is
    selected, a tick on each row marks the all-teams value for that scenario,
    so the selection can be compared with all teams row by row.

    starred: optional text; scenarios whose names contain it are marked
    with " *", explained in a note under the chart."""
    df = results[["scenario_label", f"{metric}_mean", f"{metric}_low_95",
                  f"{metric}_high_95"]].copy()
    df.columns = ["scenario", "mean", "low", "high"]
    df["is_base"] = df["scenario"] == SCENARIO_PARTS["base"]
    base_value = df.loc[df["is_base"], "mean"].iloc[0]
    df["text"] = [
        f"{m:{fmt}}" if is_base else f"{m:{fmt}} ({m - base_value:+{fmt}})"
        for m, is_base in zip(df["mean"], df["is_base"])]
    order = list(df["scenario"])
    df["name"] = [f"{s} *" if starred and starred in s else s
                  for s in df["scenario"]]
    if compare is not None:
        cmp_df = compare[["scenario_label", f"{metric}_mean"]].copy()
        cmp_df.columns = ["scenario", "all_teams"]
    # Axis long enough for the bars, their intervals and any comparison ticks
    x_max = max(df["high"].max(),
                cmp_df["all_teams"].max() if compare is not None else 0)
    # Scenario names are drawn as a text layer (see names below), not as axis
    # labels: Vega dropped every other axis label on some charts even with
    # labelOverlap off, whereas a text mark is always drawn, one per bar
    y = alt.Y("scenario:N", sort=order, title=None,
              axis=alt.Axis(labels=False, ticks=False))
    bars = alt.Chart(df).mark_bar().encode(
        # Bracketed units on a second line: in a half-width chart the full
        # title is wider than the chart and Vega cuts it off
        # Extra room on the right for the value labels; the axis still starts
        # at zero, as bar lengths are compared
        y=y, x=alt.X("mean:Q", title=label.replace(" (", "\n(").split("\n"),
                     scale=alt.Scale(domain=[0, 1.35 * x_max])),
        color=alt.condition("datum.is_base", alt.value(BASE_COLOUR), alt.value(colour)),
        tooltip=[alt.Tooltip("scenario:N", title="Scenario"),
                 alt.Tooltip("mean:Q", title="Mean", format=fmt),
                 alt.Tooltip("low:Q", title="95% interval, low", format=fmt),
                 alt.Tooltip("high:Q", title="95% interval, high", format=fmt)])
    errors = alt.Chart(df).mark_rule(color="black").encode(
        y=y, x="low:Q", x2="high:Q")
    # Labels just beyond the end of each interval line, so they never overlap it
    labels = alt.Chart(df).mark_text(align="left", dx=4, fontSize=12).encode(
        y=y, x="high:Q", text="text:N")
    base_line = alt.Chart(pd.DataFrame({"x": [base_value]})).mark_rule(
        color="#555555", strokeDash=[4, 3]).encode(x="x:Q")
    # Scenario name for every bar, right-aligned just left of the axis
    names = alt.Chart(df).mark_text(align="right", dx=-8, fontSize=12,
                                    color="#555555").encode(
        y=y, x=alt.value(0), text="name:N")
    layers = [bars, errors, base_line, labels, names]
    title = [f"Black lines: 95% interval across {info['trials']} simulation runs"]
    if compare is not None:
        layers.append(alt.Chart(cmp_df).mark_tick(
            color=COMPARE_COLOUR, thickness=4, size=24).encode(
            y=y, x="all_teams:Q",
            tooltip=[alt.Tooltip("scenario:N", title="Scenario"),
                     alt.Tooltip("all_teams:Q", title="All teams combined",
                                 format=fmt)]))
        title.append("Pink ticks: all teams combined")
    return alt.layer(*layers).properties(
        # 44 px per bar, so rows are well spaced and easy to read
        height=44 * len(df) + 20,
        # Bold heading (e.g. "Thrombolysis use") with the notes beneath it
        title=alt.TitleParams(heading or "", subtitle=title, fontSize=18,
                              fontWeight="bold", anchor="start",
                              subtitleFontSize=12, subtitleColor="#555555",
                              offset=8))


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
            lambda v: "–" if pd.isna(v) else f"{v:+{fmt}}")
    return table


def strip_plots(params, adjustments, parameters, selected_teams):
    """One strip of all teams per parameter, as used in the model.

    Teams are coloured by whether they provide thrombectomy themselves, as
    the two kinds of team have different pathways. Teams whose value was
    pulled in to the 1.5 x IQR fences are drawn as diamonds (with the
    original value in the tooltip), so the adjustment is visible on the plot
    itself. Selected teams are red."""
    charts = []
    for col, (label, model_params) in parameters.items():
        df = params[["stroke_team", "mt_centre", col]].dropna(subset=[col]).rename(
            columns={col: "value"})
        df["Type"] = df["mt_centre"].map({True: MT_TYPE, False: IVT_TYPE})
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
        df["selected"] = df["stroke_team"].isin(selected_teams)
        x = alt.X("value:Q", title=None, scale=alt.Scale(zero=False),
                  axis=alt.Axis(grid=False))
        # Random vertical jitter spreads out overlapping teams; y has no meaning
        y = alt.Y("jitter:Q", axis=None, scale=alt.Scale(domain=[-0.2, 1.2]))
        shape = alt.Shape("Point:N", scale=alt.Scale(
            domain=["As estimated", "Pulled in to 1.5 × IQR fence"],
            range=["circle", "diamond"]), legend=None)
        colour = alt.Color("Type:N", scale=alt.Scale(
            domain=list(TYPE_COLOURS), range=list(TYPE_COLOURS.values())),
            legend=None)
        tooltip = [alt.Tooltip("stroke_team:N", title="Team"),
                   alt.Tooltip("Type:N", title="Type"),
                   alt.Tooltip("value:Q", title="Value used in model", format=".1f"),
                   alt.Tooltip("original:N", title="Pulled in (original → used)")]
        base = alt.Chart(df).transform_calculate(jitter="random()")
        others = base.transform_filter("!datum.selected").mark_point(
            filled=True, size=40, opacity=0.6).encode(
            x=x, y=y, shape=shape, color=colour, tooltip=tooltip)
        chosen = base.transform_filter("datum.selected").mark_point(
            filled=True, size=160, color=RED, opacity=1, stroke="white",
            strokeWidth=1).encode(x=x, y=y, shape=shape, tooltip=tooltip)
        charts.append(alt.layer(others, chosen).properties(
            width=760, height=60,
            title=alt.TitleParams(label, anchor="start", fontSize=13)))
    # Stacked strips, each with its own x scale; one shared shape legend
    return alt.vconcat(*charts, spacing=18).resolve_scale(x="independent")


def change_text(name, now, target, unit, fmt=".0f"):
    """'Name now → target unit', or a note that the team already meets the
    target (scenarios only ever raise a team to a target, never lower it)."""
    if abs(now - target) < 0.05:
        return f"{name} already {now:{fmt}}{unit}: no change"
    return f"{name} {now:{fmt}}{unit} → {target:{fmt}}{unit}"


def improvement_levers(model, p, info):
    """What each single change means for one team: its current value(s) and
    the value(s) used in the scenario, written out from the team's own
    parameters and the scenario targets (the same rules as the model)."""
    tl, mt = info["thrombolysis"], info["thrombectomy"]
    if model == "thrombolysis":
        target = tl["speed_target_mins"]
        onset_target = max(p["onset_known_pct"], tl["onset_known_target_pct"])
        bench = min(p["thrombolysis_if_scanned_in_time_pct"] * p["benchmark_ratio"], 100)
        return {
            # The speed scenario sets these values for every team, so a team
            # already faster than the target is shown with its value replaced
            "speed": "; ".join([
                f"Arrival-to-scan {p['arrival_to_scan_median']:.0f} → {target} min",
                f"scan-to-thrombolysis {p['scan_to_thrombolysis_median']:.0f} → "
                f"{target} min",
                f"scanned within 4 hours of arrival {p['scan_within_4hrs_pct']:.0f}% → "
                f"{tl['speed_scan_within_4hrs_pct']:.0f}%"]),
            "onset": change_text("Onset time known", p["onset_known_pct"],
                                 onset_target, "%", ".1f"),
            "benchmark": change_text(
                "Thrombolysis if scanned within 4 hours of onset",
                p["thrombolysis_if_scanned_in_time_pct"], bench, "%", ".1f")
                + f" (benchmark ratio {p['benchmark_ratio']:.2f})",
            "ambo": change_text(
                "Onset-to-arrival, median", p["onset_to_arrival_median"],
                max(p["onset_to_arrival_median"] - tl["ambo_saving_mins"], 1), " min"),
        }
    onset_target = max(p["onset_known_pct"], mt["onset_known_target_pct"])
    mt_target = max(p["thrombectomy_pct"], mt["mt_rate_target_pct"])
    if p["mt_centre"]:
        # Net delay is the extra delay from first attending a unit that has to
        # transfer patients, so it does not apply to thrombectomy centres
        net = "Not applicable: thrombectomy centre (no transfer needed)"
    else:
        net = change_text("Net delay", p["net_delay"],
                          min(p["net_delay"], mt["net_delay_target_mins"]), " min")
    return {
        "onset": change_text("Onset time known", p["onset_known_pct"],
                             onset_target, "%", ".1f"),
        "mt_rate": change_text("Thrombectomy (arrivals within 6 hours)",
                               p["thrombectomy_pct"], mt_target, "%", ".1f"),
        "net_delay": net,
    }


def improvements_table(results, levers, spec):
    """One row per single change plus all changes combined: what changes for
    the team, and the change in treatment use and good outcomes compared with
    current practice for this team alone."""
    by_scenario = results.set_index("scenario")
    use, outcome = spec["use_metric"], spec["outcome_metric"]
    base = by_scenario.loc["base"]
    all_changes = by_scenario.index[-1]   # The last scenario combines every change
    rows = []
    for scenario, text in list(levers.items()) + [
            (all_changes, "All changes above together")]:
        r = by_scenario.loc[scenario]
        rows.append({
            "Change": scenario_label(scenario),
            "What changes for this team": text,
            spec["use_change_label"]: f"{r[f'{use}_mean'] - base[f'{use}_mean']:+.1f}",
            spec["outcome_change_label"]:
                f"{r[f'{outcome}_mean'] - base[f'{outcome}_mean']:+.1f}"})
    return pd.DataFrame(rows)


def thrombectomy_outcome_note(results, ivt_given_mt_pct):
    """Note under the thrombectomy outcomes chart: the benefit includes
    thrombolysis (with the observed share of thrombectomy patients given it
    first, all teams combined, as team-level shares are not in the app's
    data), and onset known changes thrombolysis use as well."""
    ivt = results.set_index("scenario")["thrombolysis_pct_mean"]
    base, onset = ivt["base"], ivt["onset"]
    return (
        "Outcome benefit is from thrombolysis and thrombectomy together: "
        "patients in this model can receive either or both. "
        f"Across all teams, {ivt_given_mt_pct:.1f}% of thrombectomy patients "
        "receive thrombolysis first, at the unit they first arrive at (each "
        "team's observed proportion is used in the model). "
        f"\\* Onset known also raises thrombolysis use (from {base:.1f}% "
        f"to {onset:.1f}% of patients), as more patients are known to "
        "arrive in time for it. Much of the outcome gain in the starred "
        "scenarios comes from this extra thrombolysis, not from "
        "thrombectomy.")


def scenario_definitions(model, info):
    """Short definition of each scenario, with this run's targets, shown under
    the scenario charts so the bars can be read without opening the methods."""
    tl, mt = info["thrombolysis"], info["thrombectomy"]
    if model == "thrombolysis":
        items = [
            ("Current practice", "each team's pathway as now (simulated)."),
            ("Speed", f"arrival-to-scan and scan-to-thrombolysis both "
                      f"{tl['speed_target_mins']} minutes, with "
                      f"{tl['speed_scan_within_4hrs_pct']:.0f}% scanned within 4 hours "
                      f"of arrival."),
            ("Onset known", f"proportion of patients with a known onset time raised "
                            f"to {tl['onset_known_target_pct']:.1f}% (upper quartile "
                            f"of teams), if lower."),
            ("Benchmark decisions", f"thrombolysis decisions as the "
                                    f"{tl['benchmark_teams']} benchmark teams would "
                                    f"make them."),
            ("Ambulance", f"median onset-to-arrival {tl['ambo_saving_mins']} minutes "
                          f"shorter."),
        ]
    else:
        items = [
            ("Current practice", "each team's pathway as now (simulated)."),
            ("Onset known", f"proportion with a known onset time raised to "
                            f"{mt['onset_known_target_pct']:.1f}% (upper quartile of "
                            f"teams), if lower. This also raises thrombolysis use, as more "
                            f"patients are known to arrive in time for it."),
            ("Thrombectomy rate", f"thrombectomy for arrivals within "
                                  f"{mt['arrival_window_mins'] // 60} hours raised to "
                                  f"the upper quartile of thrombectomy centres "
                                  f"({mt['mt_rate_target_pct']:.1f}%), if lower."),
            ("Net delay", f"extra delay to thrombectomy at IVT-only units, beyond "
                          f"the transfer journey, cut to "
                          f"{mt['net_delay_target_mins']:.0f} minutes (lower quartile), "
                          f"if longer. Does not apply to thrombectomy centres."),
        ]
    lines = [f"- **{name}:** {text}" for name, text in items]
    example = f"{items[1][0]} + {items[2][0]}"
    lines.append(f"- **Combined scenarios** (names joined by \"+\", e.g. "
                 f"\"{example}\"): each of the named changes, applied together.")
    return "\n".join(lines)


def colour_key(selected, k):
    """Key to the parameter plots, in the plots' own colours and symbols.
    Written as HTML so the colours match the chart exactly (Streamlit's named
    markdown colours are different shades)."""
    def item(symbol, colour, text):
        return (f'<span style="color:{colour};font-size:1.2em">{symbol}</span>'
                f'&nbsp;{text}')
    items = [item("●", TYPE_COLOURS[MT_TYPE], "Thrombectomy centre"),
             item("●", TYPE_COLOURS[IVT_TYPE], "IVT-only unit")]
    if selected:
        items.append(item("●", RED, "Selected"))
    items.append(item("◆", "#555555",
                      f"Pulled in to the {k} × IQR fence (hover for the original value)"))
    return "Key: " + " &nbsp;&nbsp; ".join(items)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

data = load_data(files_version())
info = data["info"]
adjustments = data["adjustments"]
k = info["iqr_multiplier"]
tl, mt = info["thrombolysis"], info["thrombectomy"]

# Whether each team provides thrombectomy itself (same flag in both files)
team_is_mtc = data["thrombectomy_parameters"].set_index("stroke_team")["mt_centre"]
for model in MODELS:
    data[f"{model}_parameters"]["mt_centre"] = (
        data[f"{model}_parameters"]["stroke_team"].map(team_is_mtc))
# The models cover patients arriving by ambulance only (as in SAMueL-2, as the
# modelled pathway starts with an ambulance arrival). The ambulance share of all
# admissions is shown wherever results appear, so they are not read as covering
# every patient.
tl_params = data["thrombolysis_parameters"]
tl_params["ambulance_pct"] = 100 * tl_params["admissions"] / tl_params["all_admissions"]
all_admissions = tl_params.set_index("stroke_team")["all_admissions"]


def ambulance_share(teams_in):
    """Ambulance admissions, admissions by any arrival mode, and the
    percentage, for a set of teams (all teams if empty)."""
    rows = tl_params[tl_params["stroke_team"].isin(teams_in)] if teams_in else tl_params
    n, a = rows["admissions"].sum(), rows["all_admissions"].sum()
    return n, a, 100 * n / a


# Share of each team's ambulance admissions in the thrombectomy model's
# population (ischaemic stroke, NIHSS > 5). Thrombectomy results are per 1,000
# of these patients, so this shows how they relate to all admissions.
admissions = data["thrombolysis_parameters"].set_index("stroke_team")["admissions"]
mt_params = data["thrombectomy_parameters"]
mt_params["ischaemic_nihss_gt5_pct"] = (
    mt_params["patients"] / mt_params["stroke_team"].map(admissions) * 100)


def nihss_share(teams_in):
    """Patients with ischaemic stroke and NIHSS > 5, admissions, and the
    percentage, for a set of teams (all teams if empty)."""
    rows = mt_params[mt_params["stroke_team"].isin(teams_in)] if teams_in else mt_params
    n, a = rows["patients"].sum(), rows["stroke_team"].map(admissions).sum()
    return n, a, 100 * n / a


def nihss_text(teams_in):
    """'X% of ambulance admissions and Y% of all admissions' for the patients
    with ischaemic stroke and NIHSS > 5 arriving by ambulance (all teams if
    empty). All admissions include every arrival mode."""
    n, _, pct = nihss_share(teams_in)
    all_adm = ambulance_share(teams_in)[1]
    return (f"**{pct:.1f}%** of ambulance admissions and **{100 * n / all_adm:.1f}%** "
            f"of all admissions (any arrival mode)")


GROUPS = {info["group_labels"]["mt_centre"]: True,
          info["group_labels"]["ivt_only"]: False}
# Teams listed by type, so a user can find thrombectomy centres and IVT-only
# units separately; the label shows each team's type
teams = sorted(team_is_mtc.index, key=lambda t: (not team_is_mtc[t], t))
st.title("Pathway improvements")
# Plain English summary first; it replaces the page's own introduction
show_summary("pathway_improvements")
_n, _a, _pct = ambulance_share([])
st.markdown(
    f"**Ambulance arrivals only.** The models cover patients who arrived by "
    f"ambulance: {_n:,} of {_a:,} admissions ({_pct:.1f}%) in "
    f"{info['years'][0]} to {info['years'][-1]}. Patients arriving by other means "
    f"are not included, so all rates and results are per ambulance admission.")
st.markdown(
    "**How to read this page.** Each scenario changes one or more steps of the "
    "pathway. The key "
    "result is **additional patients with a good outcome per 1,000**: how many more "
    "patients would leave hospital with little or no disability (mRS 0-1 for "
    "thrombolysis; mRS 0-2, independent, for thrombectomy) than with no treatment. "
    "Compare a scenario with *Current practice* to see the gain from that change. "
    "Choose all teams, thrombectomy centres or IVT-only units combined, or a single "
    "team, below."
)

# The team picker is the first thing on the page, as the page is mainly used to
# look at one team's possible improvements
team = st.selectbox(
    "Stroke team", [ALL_TEAMS] + list(GROUPS) + teams, key="pi_team",
    format_func=lambda t: (f"{t} ({MT_TYPE.lower() if team_is_mtc[t] else IVT_TYPE})"
                           if t in team_is_mtc.index else t),
    help="One team, to see its possible improvements; or all teams, "
         "thrombectomy centres or IVT-only units combined. Team names are "
         "anonymised (the same codes as on the Thrombolysis decisions page).")
single_team = team in team_is_mtc.index
# Teams to highlight on the parameter plots: the chosen team, or every team
# in a chosen group
if single_team:
    selected_teams = [team]
elif team in GROUPS:
    selected_teams = list(team_is_mtc.index[team_is_mtc == GROUPS[team]])
else:
    selected_teams = []


def team_results(model, selection=None):
    """Results from one model for the current selection (or another selection,
    such as all teams combined), with readable scenario names."""
    selection = team if selection is None else selection
    results = data[f"{model}_results"]
    results = results[results["stroke_team"] == selection].copy()
    results["scenario_label"] = results["scenario"].map(scenario_label)
    return results


# --- Possible improvements for the chosen team (shown first) -----------------
if single_team:
    team_type = MT_TYPE.lower() if team_is_mtc[team] else IVT_TYPE
    st.header(f"Possible improvements for team {team} ({team_type})")
    _n, _a, _pct = ambulance_share([team])
    st.markdown(
        f"Team {team} had **{_n:,} ambulance admissions**, {_pct:.1f}% of its "
        f"{_a:,} admissions (all teams: {ambulance_share([])[2]:.1f}%). Below: each "
        "key change to the pathway, what it means for this team (its current value "
        "→ the value in the scenario), and the change in treatment use and good "
        "outcomes compared with the team's current practice (simulated). The "
        "changes with the largest gains are where improvement is likely to help "
        "most patients.")

    # Label the team's results if the outlier step changed any of its values
    team_adj = adjustments[adjustments["stroke_team"] == team]
    if not team_adj.empty:
        st.warning(
            f"**{len(team_adj)} of this team's values were pulled in to the {k} × IQR "
            f"fences** before simulation, so its results use the adjusted values:",
            icon=":material/tune:")
        st.dataframe(
            team_adj[["model", "label", "original", "adjusted", "unit"]].rename(columns={
                "model": "Model", "label": "Parameter", "original": "Original",
                "adjusted": "Used in model", "unit": "Unit"}).round(2),
            hide_index=True, width="stretch")

    for model, spec in MODELS.items():
        results = team_results(model)
        metrics = spec["metrics"]
        st.subheader(spec["tab"])
        if model == "thrombectomy":
            st.markdown(
                f"Patients arriving by ambulance with ischaemic stroke and NIHSS > 5, "
                f"the patients this model covers: {nihss_text([team])} for this team "
                f"(all teams: {nihss_text([])}). Results are per 1,000 of these "
                f"patients.")
        by_scenario = results.set_index("scenario")
        base, best = by_scenario.loc["base"], by_scenario.iloc[-1]
        # Headline: now, and with every change together
        m1, m2 = st.columns(2)
        for column, metric in [(m1, spec["use_metric"]),
                               (m2, spec["outcome_metric"])]:
            label, fmt = metrics[metric]
            column.metric(
                f"{label}: with all changes",
                f"{best[f'{metric}_mean']:{fmt}}",
                delta=f"{best[f'{metric}_mean'] - base[f'{metric}_mean']:+{fmt}}",
                help=f"Now {base[f'{metric}_mean']:{fmt}}.")
        params_row = data[f"{model}_parameters"].set_index("stroke_team").loc[team]
        st.dataframe(
            improvements_table(results, improvement_levers(model, params_row, info),
                               spec),
            hide_index=True, width="stretch")
    st.caption(
        "Each single change is applied on its own; the last row of each table "
        "applies them together, which can give more than the sum of the single "
        "changes. Full results, with 95% intervals, are in the tabs below.")

with st.expander("How the model works"):
    years = info["years"]
    st.markdown(
        f"""
**Data.** {info['admissions']:,} admissions arriving by ambulance at
{info['stroke_teams']} stroke teams in England and Wales, {years[0]} to
{years[-1]} (Sentinel Stroke National Audit Programme), at teams with at least
{info['min_admissions']} such admissions. These are
{100 * info['admissions'] / info['all_admissions']:.1f}% of the
{info['all_admissions']:,} admissions at these teams; patients arriving by
other means are not modelled, as the pathway modelled starts with an ambulance
arrival (as in SAMueL-2).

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
({mt['patients']:,} patients arriving by ambulance: {100 * mt['patients'] / info['admissions']:.1f}% of
ambulance admissions and {100 * mt['patients'] / info['all_admissions']:.1f}% of all
admissions; {mt['eligible']:,} arriving within
{mt['arrival_window_mins'] // 60} hours of known onset, who are the only ones
who can be treated in the model), counted at the team they first arrived at.
{mt['mt_centres']} teams are thrombectomy centres and {mt['ivt_only_units']}
are IVT-only units. Thrombectomy patients receive thrombolysis at the unit they
first arrived at, before thrombectomy, at each team's observed rate
({mt['ivt_given_mt_pct']:.0f}% across all teams; teams with few thrombectomy
patients use this pooled rate). Scenarios:

- **Onset known:** proportion with known onset raised to
  {mt['onset_known_target_pct']:.1f}% (upper quartile of teams), if lower. This also raises
  thrombolysis use, as more patients are known to arrive in time for it.
- **Thrombectomy rate:** raised to {mt['mt_rate_target_pct']:.1f}% of arrivals
  within 6 hours (upper quartile of thrombectomy centres), if lower.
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
reduced, and utility gained. In the thrombectomy model the benefit is from
thrombolysis and thrombectomy together.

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
    f"numbers or recording issues) do not dominate the results. Pulled-in values "
    f"are shown as ◆ on the parameter plots and listed in full under each tab.",
    icon=":material/info:")

st.header("Full results")
tabs = st.tabs([m["tab"] for m in MODELS.values()])
for tab, (model, spec) in zip(tabs, MODELS.items()):
    with tab:
        results = team_results(model)
        model_adj = adjustments[adjustments["model"] == model]
        metrics = spec["metrics"]

        if single_team:
            st.subheader(f"All scenarios for team {team}")
        else:
            st.subheader(f"All scenarios for {team[0].lower() + team[1:]}")
        _n, _a, _pct = ambulance_share(selected_teams)
        st.markdown(f"Ambulance admissions: **{_n:,}**, {_pct:.1f}% of all "
                    f"{_a:,} admissions.")
        if model == "thrombectomy":
            st.markdown(
                f"**Ischaemic stroke with NIHSS > 5, arriving by ambulance:** "
                f"{nihss_text(selected_teams)}. Results are per 1,000 of these patients.")

        # Use and outcome charts one below the other, each full width, each
        # with a heading (drawn as the chart title) saying what it shows
        treatment = "Thrombolysis" if model == "thrombolysis" else "Thrombectomy"
        for heading, metric, colour in [
                (f"{treatment} use", spec["use_metric"], USE_COLOUR),
                ("Outcomes", spec["outcome_metric"], OUTCOME_COLOUR)]:
            label, fmt = metrics[metric]
            # All teams combined as a comparison whenever something narrower
            # (a team or a group of teams) is selected
            compare = None if team == ALL_TEAMS else team_results(model, ALL_TEAMS)
            # Onset known also raises thrombolysis, so on the thrombectomy
            # outcomes chart its bars are starred and a note added beneath
            starred = ("Onset known" if model == "thrombectomy"
                       and metric == spec["outcome_metric"] else None)
            st.altair_chart(
                scenario_chart(results, metric, label, fmt, colour, compare,
                               heading=heading, starred=starred),
                width="stretch")
            if starred:
                st.caption(thrombectomy_outcome_note(
                    results, info["thrombectomy"]["ivt_given_mt_pct"]))
        st.caption(
            f"Bars are means of {info['trials']} simulation runs. Labels show "
            f"each value and, in brackets, the change from current practice (dashed "
            f"line); for percentages the change is in percentage points. Outcomes "
            f"are compared with no treatment, per 1,000 {spec['population']}. "
            f"Error bars (black lines): the range containing 95% of the "
            f"{info['trials']} simulation runs, showing how much the result varies "
            f"from run to run because of chance in the simulation. If two scenarios' "
            f"error bars do not overlap, the difference between them is not due to "
            f"that chance. They do not include uncertainty in the audit data or in "
            f"the models, so the true uncertainty is larger.")
        st.markdown("**Scenarios**\n\n" + scenario_definitions(model, info))

        st.subheader("All results")
        st.caption(
            "Each value is the mean (95% interval) across simulation runs. "
            "'Change' columns are the difference from current practice.")
        st.dataframe(results_table(results, metrics), hide_index=True,
                     width="stretch")
        st.download_button(
            "Download results (.csv)",
            results.drop(columns="scenario_label").to_csv(index=False).encode("utf-8"),
            file_name=f"pathway_{model}_{team.replace(' ', '_')}.csv",
            mime="text/csv", key=f"download_{model}")

        st.subheader("Team pathway parameters")
        st.markdown(
            "These are the steps of the pathway that the model uses, for every team. "
            "Each dot is a stroke team, showing the value used in the model, "
            "coloured by whether the team provides thrombectomy itself. A team at "
            "the slow or low end of a step has the most room to improve it.")
        if model == "thrombolysis":
            st.caption(
                "Benchmark / observed thrombolysis ratio: the team's thrombolysis use "
                "if its patients were assessed as the benchmark teams would, divided "
                "by its own use (patients arriving within 4 hours of known onset). "
                "Above 1 means benchmark teams would treat more of these patients.")
        st.markdown(colour_key(bool(selected_teams), k), unsafe_allow_html=True)
        if model == "thrombectomy":
            st.caption(
                "Thrombectomy rates and arrival-to-puncture times differ by design "
                "between thrombectomy centres and IVT-only units, so their fences "
                "were set within each group. Pooled values used for teams with too "
                "few patients for their own estimate were not adjusted.")
        st.altair_chart(strip_plots(data[f"{model}_parameters"], model_adj,
                                    spec["parameters"], selected_teams))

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
