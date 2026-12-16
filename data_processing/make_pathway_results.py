"""
Run the pathway improvement simulations for the SAMueL-3 Streamlit app.

LOCAL USE ONLY. This script reads patient-level data from data/ (which is
never available to the app or to GitHub) and writes aggregated results to
streamlit_data/pathway/. The app reads only those output files; it must never
import or run this script.

Run from the project root, in an environment with the stroke-outcome package
(see env.yml):
    python data_processing/make_pathway_results.py

Methods follow the SAMueL-3 notebook
8_clinical_pathway_simulation/01_pathway_improvement.ipynb
(https://github.com/samuel-book/samuel-3), using copies of its modules in
data_processing/pathway_utils/, with the same settings. One step is added for
the app: outlying team parameters are pulled in to the 1.5 x IQR (Tukey)
fences before simulation, and every value changed is saved so the app can
label it (see pathway_utils/outliers.py for why).

Inputs (data/):
    cleaned_data.csv                Patient-level SSNAP data
    stroke_hospitals_2025.csv       Each unit's postcode and thrombectomy
                                    transfer unit (from the samuel-3 repo)
    inter_hospital_pivoted_time_google_tues11am.csv
                                    Google road travel times between units
                                    (minutes), Tuesday 11am
    stroke_team_id_map.csv          Stroke team name -> anonymised code (the
                                    codes used on the Thrombolysis decisions
                                    page)

Outputs (streamlit_data/pathway/):
    thrombolysis_results.csv   Thrombolysis pathway model: mean and 95%
        interval across trials of each metric, by scenario, for all teams
        combined ("All teams combined"), for thrombectomy centres and for
        IVT-only units combined, and for each anonymised team.
    thrombectomy_results.csv   As above for the thrombectomy model (ischaemic
        stroke with NIHSS > 5).
    thrombolysis_parameters.csv / thrombectomy_parameters.csv
        Each team's pathway parameters as used in the model (after outliers
        were pulled in), in readable units (percentages and median minutes).
        The thrombolysis file also holds each team's ambulance admissions
        (modelled) and admissions by any arrival mode, for the same years.
    outlier_adjustments.csv    Every parameter value pulled in to the fences:
        team, parameter, original and adjusted value, and the fences.
    pathway_info.json          Settings, selection counts, pooled values and
        scenario targets, for the app's text.

Disclosure control: outputs are team-level summaries and simulated results
only. Teams are identified by anonymised codes; patient counts below 10 are
not saved (the per-team LVO counts used for the pooled LVO proportion are
dropped), and the script checks that no output holds patient-level columns or
real team names before saving.
"""

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from pathway_utils import (
    load_and_select, calculate_sim_parameters, ThrombolysisBenchmark,
    PathwayModel, SCENARIOS, calculate_mt_parameters, ThrombectomyModel,
    MT_SCENARIOS, load_expected_transfer_times, pull_in_outliers)
from pathway_utils.pathway_model import METRICS
from pathway_utils.mt_model import MT_METRICS

# --- File locations (relative to the project root) ---------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_FILE = DATA_DIR / "cleaned_data.csv"
HOSPITALS_FILE = DATA_DIR / "stroke_hospitals_2025.csv"
TRAVEL_TIME_FILE = DATA_DIR / "inter_hospital_pivoted_time_google_tues11am.csv"
TEAM_ID_FILE = DATA_DIR / "stroke_team_id_map.csv"
OUTPUT_DIR = ROOT / "streamlit_data" / "pathway"

# --- Settings: as the SAMueL-3 notebook, so app and paper agree (except TRIALS)
SEED = 42                   # Random seed for model fitting and simulation
TRIALS = 100                # Simulation replications per team and scenario.
                            # The notebook uses 30; 100 narrows the simulation
                            # intervals, which matters most for single teams
LIMIT_TO_AMBULANCE = True   # As in SAMueL-2: the pathway modelled starts with
                            # an ambulance arrival
YEARS = [2024, 2025]        # Recent years, so results reflect current practice
MIN_ADMISSIONS = 100        # Teams with fewer records give unstable parameters
N_BENCHMARK_TEAMS = 25
LVO_SOURCE = "pooled"       # Team LVO recording is too patchy for team values
MT_CENTRE_COL = "thrombectomy_centre"
MT_ARRIVAL_WINDOW = 360     # Thrombectomy model: arrival within 6 hours
MIN_N = 10                  # Min patients for a team's own time estimate
NET_DELAY_TARGET = None     # None = lower quartile of IVT-only teams
IVT_GIVEN_MT = None         # None = each team's observed share of thrombectomy
                            # patients given thrombolysis (pooled if < MIN_N)
CAP_NET_DELAY = True        # The notebook's own 1.5 x IQR cap on net delay
IQR_MULTIPLIER = 1.5        # Fences for pulling in outlying parameters

ALL_TEAMS = "All teams combined"
# Combined results are also given separately for teams that provide
# thrombectomy themselves and for those that transfer patients for it, because
# the two kinds of team have different pathways and different scope to improve
GROUP_LABELS = {True: "All thrombectomy centres", False: "All IVT-only units"}

# Thrombolysis model parameters checked for outliers. Counts and parameters
# the simulation does not use (e.g. age_80_plus) are left alone; changing
# them would have no effect.
THROMBOLYSIS_OUTLIER_COLUMNS = [
    "onset_known", "known_arrival_within_4hrs",
    "onset_arrival_mins_mu", "onset_arrival_mins_sigma",
    "scan_within_4_hrs",
    "arrival_scan_arrival_mins_mu", "arrival_scan_arrival_mins_sigma",
    "eligible", "scan_needle_mins_mu", "scan_needle_mins_sigma",
    "benchmark_ratio"]

# Readable names and units for parameters, used in the outputs so the app
# never has to know about log-normal parameters. "median" = exp(mean of log
# minutes), the median of the fitted log-normal distribution.
PARAMETER_LABELS = {
    # Thrombolysis model
    "onset_known": ("Onset time known", "%"),
    "known_arrival_within_4hrs": ("Arrival within 4 hours (of known onset)", "%"),
    "onset_arrival_mins_mu": ("Onset-to-arrival, median", "median"),
    "onset_arrival_mins_sigma": ("Onset-to-arrival, spread (log SD)", "log SD"),
    "scan_within_4_hrs": ("Scanned within 4 hours of arrival", "%"),
    "arrival_scan_arrival_mins_mu": ("Arrival-to-scan, median", "median"),
    "arrival_scan_arrival_mins_sigma": ("Arrival-to-scan, spread (log SD)", "log SD"),
    "eligible": ("Thrombolysis if scanned within 4 hours of onset", "%"),
    "scan_needle_mins_mu": ("Scan-to-thrombolysis, median", "median"),
    "scan_needle_mins_sigma": ("Scan-to-thrombolysis, spread (log SD)", "log SD"),
    "benchmark_ratio": ("Benchmark / observed thrombolysis ratio", "ratio"),
    # Thrombectomy model
    "p_known": ("Onset time known", "%"),
    "p_within_window": ("Arrival within 6 hours (of known onset)", "%"),
    "p_mt": ("Thrombectomy (arrivals within 6 hours)", "%"),
    "p_ivt_given_no_mt": ("Thrombolysis without thrombectomy (arrivals within 6 hours)", "%"),
    "ota_mu": ("Onset-to-arrival (thrombectomy patients), median", "median"),
    "ota_sigma": ("Onset-to-arrival (thrombectomy patients), spread (log SD)", "log SD"),
    "otn_mu": ("Onset-to-thrombolysis, median", "median"),
    "otn_sigma": ("Onset-to-thrombolysis, spread (log SD)", "log SD"),
    "atp_mu": ("Arrival-to-puncture, median", "median"),
    "atp_sigma": ("Arrival-to-puncture, spread (log SD)", "log SD"),
    "net_delay": ("Net delay to thrombectomy at IVT-only unit", "minutes"),
}

# Patient-level fields that must never appear as columns in any output
PATIENT_COLUMNS = {
    "age", "onset_to_arrival_time", "arrival_to_scan_time",
    "scan_to_thrombolysis_time", "stroke_severity", "prior_disability",
    "onset_to_thrombolysis_time", "arrival_to_thrombectomy_time",
    "onset_to_thrombectomy_time", "thrombolysis", "thrombectomy", "lvo",
    "infarction", "benchmark_vote", "benchmark_decision"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def readable(parameter, value):
    """Convert a model parameter to the units shown in the app: log-normal
    means become median minutes, proportions become percentages."""
    unit = PARAMETER_LABELS[parameter][1]
    if unit == "median":
        return float(np.exp(value))
    if unit == "%":
        return float(value) * 100
    return float(value)


def group_summary(trial_results, team_group, size_col, metrics, time_metric,
                  rate_metric, scenarios):
    """Mean and 95% interval across trials for groups of teams combined.

    Uses the same weighting as the models' own all-teams summary, so a group
    of one type of team is comparable with all teams: rates and outcomes are
    weighted by team size, and the mean treatment time by the number treated.
    Combining within each trial before taking the interval keeps the
    interval a measure of simulation variation for the group as a whole."""
    df = trial_results.copy()
    df["group"] = df["stroke_team"].map(team_group)
    weighted = [m for m in metrics if m != time_metric]
    for m in weighted:
        df[m] = df[m] * df[size_col]
    df["n_treated"] = trial_results[rate_metric] / 100 * df[size_col]
    df["time_x_treated"] = trial_results[time_metric].fillna(0) * df["n_treated"]
    combined = df.groupby(["group", "scenario", "trial"]).sum(numeric_only=True)
    for m in weighted:
        combined[m] = combined[m] / combined[size_col]
    combined[time_metric] = combined["time_x_treated"] / combined["n_treated"]
    grouped = combined.groupby(["scenario", "group"])
    out = pd.concat({
        "mean": grouped[metrics].mean(),
        "low_95": grouped[metrics].quantile(0.025),
        "high_95": grouped[metrics].quantile(0.975)}, axis=1)
    out.columns = [f"{m}_{stat}" for stat, m in out.columns]
    out.index = out.index.set_names(["scenario", "stroke_team"])
    # Same scenario order as the other results
    return out.reindex(pd.MultiIndex.from_product(
        [scenarios, sorted(team_group.unique())],
        names=["scenario", "stroke_team"]))


def tidy_results(summary, group_results, team_results, team_codes):
    """Combine all-teams, group and per-team results into one long table,
    with anonymised team codes, so the app reads a single file per model."""
    national = summary.copy()
    national.index = pd.MultiIndex.from_product(
        [national.index, [ALL_TEAMS]], names=["scenario", "stroke_team"])
    teams = team_results.copy()
    teams.index = teams.index.set_levels(
        teams.index.levels[1].map(team_codes), level="stroke_team")
    out = pd.concat([national, group_results, teams]).reset_index()
    return out.round(3)


def tidy_adjustments(report, model_name, team_codes):
    """Outlier report in readable units with anonymised team codes."""
    if report.empty:
        return pd.DataFrame()
    out = report.copy()
    out["model"] = model_name
    out["label"] = out["parameter"].map(lambda p: PARAMETER_LABELS[p][0])
    out["unit"] = out["parameter"].map(lambda p: PARAMETER_LABELS[p][1])
    # The fences are on the model's scale; converting them the same way keeps
    # them comparable with the readable values (exp() is monotonic, so a
    # fence on log minutes is still a fence on minutes)
    for col in ["original", "adjusted", "low_fence", "high_fence"]:
        out[col] = [readable(p, v) for p, v in zip(out["parameter"], out[col])]
    out["unit"] = out["unit"].replace({"median": "minutes"})
    out["stroke_team"] = out["stroke_team"].map(team_codes)
    return out[["model", "stroke_team", "parameter", "label", "unit",
                "original", "adjusted", "low_fence", "high_fence"]].round(3)


def check_output(df, name, real_team_names):
    """Stop before saving if an output could identify patients or teams."""
    bad = PATIENT_COLUMNS.intersection(df.columns)
    assert not bad, f"{name}: patient-level columns {bad}"
    text = df.astype(str).to_numpy().ravel()
    leaked = real_team_names.intersection(text)
    assert not leaked, f"{name}: real team names present, e.g. {list(leaked)[:3]}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """Fit the models, run every scenario and save the aggregated results."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Data and team codes ----------------------------------------------
    data, flow = load_and_select(DATA_FILE, limit_to_ambulance=LIMIT_TO_AMBULANCE,
                                 years=YEARS, min_admissions=MIN_ADMISSIONS)
    print(f"Selected {len(data):,} admissions at "
          f"{data['stroke_team'].nunique()} stroke teams")

    id_map = pd.read_csv(TEAM_ID_FILE).set_index("stroke_team")["stroke_team_id"]
    team_codes = id_map.reindex(sorted(data["stroke_team"].unique()))
    # Every modelled team needs a code, otherwise its real name would be saved
    assert team_codes.notna().all(), \
        f"Teams without a code: {list(team_codes.index[team_codes.isna()])}"
    real_team_names = set(id_map.index)

    # Admissions by any arrival mode in the same years, so the app can say what
    # share of all admissions the ambulance-only model covers
    all_arrivals = pd.read_csv(DATA_FILE, usecols=["stroke_team", "year"])
    all_arrivals = (all_arrivals[all_arrivals["year"].isin(YEARS)]
                    .groupby("stroke_team").size()
                    .reindex(sorted(data["stroke_team"].unique())))

    # --- Thrombolysis pathway model --------------------------------------
    params = calculate_sim_parameters(data)

    benchmark = ThrombolysisBenchmark(data, n_benchmark_teams=N_BENCHMARK_TEAMS,
                                      random_state=SEED)
    cv_auc = benchmark.cross_validated_auc(n_splits=5)
    benchmark.fit()
    print(f"Benchmark model: cross-validated ROC AUC {cv_auc.mean():.3f}")

    # The benchmark ratio is treated as a team parameter too: a team with an
    # extreme ratio would otherwise get an implausibly large benchmark effect
    params["benchmark_ratio"] = benchmark.team_results["benchmark_ratio"]
    params_model, thrombolysis_report = pull_in_outliers(
        params, THROMBOLYSIS_OUTLIER_COLUMNS, k=IQR_MULTIPLIER)
    # Clip proportions and the ratio back into their valid ranges; pulling in
    # to the fences cannot push values out, but this guards against rounding
    for col in ["onset_known", "known_arrival_within_4hrs",
                "scan_within_4_hrs", "eligible"]:
        params_model[col] = params_model[col].clip(0, 1)
    print(f"Thrombolysis model: {len(thrombolysis_report)} values pulled in "
          f"({thrombolysis_report['stroke_team'].nunique()} teams)")

    model = PathwayModel(params_model,
                         benchmark_ratio=params_model["benchmark_ratio"],
                         trials=TRIALS, seed=SEED, lvo_source=LVO_SOURCE)
    model.run(SCENARIOS)
    print("Thrombolysis scenarios done")

    # --- Thrombectomy model ----------------------------------------------
    transfer, unmatched = load_expected_transfer_times(
        HOSPITALS_FILE, TRAVEL_TIME_FILE, data["stroke_team"].unique())
    if unmatched:
        print(f"Teams without a transfer time (median used): {len(unmatched)}")
    mt_params, mt_pooled = calculate_mt_parameters(
        data, transfer["transfer_mins"], mt_centre_col=MT_CENTRE_COL,
        min_n=MIN_N, arrival_window_mins=MT_ARRIVAL_WINDOW)

    # Outliers among team estimates only (pooled fallback values are not team
    # data). Thrombectomy rate and arrival-to-puncture differ by design between
    # thrombectomy centres and IVT-only units, so their fences are set within
    # each group. Arrival-to-puncture medians at IVT-only units are left to the
    # model's own net delay cap (below), which adjusts them through net delay;
    # adjusting them here as well would move them twice.
    mt_centre = mt_params["mt_centre"]
    mt_params_model, mt_report_a = pull_in_outliers(
        mt_params, ["p_known", "p_within_window", "p_ivt_given_no_mt"],
        k=IQR_MULTIPLIER)
    mt_params_model, mt_report_b = pull_in_outliers(
        mt_params_model, ["ota_mu", "ota_sigma", "otn_mu", "otn_sigma"],
        k=IQR_MULTIPLIER,
        use={c: mt_params[f"{c.split('_')[0]}_from_team"]
             for c in ["ota_mu", "ota_sigma", "otn_mu", "otn_sigma"]})
    mt_params_model, mt_report_c = pull_in_outliers(
        mt_params_model, ["p_mt", "atp_sigma", "atp_mu"], k=IQR_MULTIPLIER,
        groups=mt_centre.map({True: "Thrombectomy centre",
                              False: "IVT-only unit"}),
        use={"atp_sigma": mt_params["atp_from_team"],
             "atp_mu": mt_params["atp_from_team"] & mt_centre})

    mt_model = ThrombectomyModel(
        mt_params_model, mt_pooled, trials=TRIALS, seed=SEED,
        net_delay_target=NET_DELAY_TARGET, ivt_given_mt=IVT_GIVEN_MT,
        cap_net_delay=CAP_NET_DELAY, iqr_multiplier=IQR_MULTIPLIER)

    # Record the model's own net delay cap in the same report, so the app
    # labels it like every other value pulled in
    low, high = mt_model.net_delay_fences
    before = mt_params_model["net_delay"]
    after = mt_model.params["net_delay"]
    changed = before.index[~np.isclose(before, after)]
    mt_report_d = pd.DataFrame({
        "stroke_team": changed, "parameter": "net_delay",
        "group": "IVT-only unit", "original": before[changed].values,
        "adjusted": after[changed].values, "low_fence": low,
        "high_fence": high})
    mt_report = pd.concat([mt_report_a, mt_report_b, mt_report_c, mt_report_d],
                          ignore_index=True)
    print(f"Thrombectomy model: {len(mt_report)} values pulled in "
          f"({mt_report['stroke_team'].nunique()} teams)")

    mt_model.run(MT_SCENARIOS)
    print("Thrombectomy scenarios done")

    # --- Outputs ------------------------------------------------------------
    # Whether each team provides thrombectomy itself, used to group results
    # in both models (the thrombolysis model has no such flag of its own)
    team_group = mt_params["mt_centre"].map(GROUP_LABELS)
    outputs = {}
    outputs["thrombolysis_results.csv"] = tidy_results(
        model.summary,
        group_summary(model.trial_results, team_group, "admissions", METRICS,
                      "onset_to_needle_mins", "thrombolysis_pct", SCENARIOS),
        model.team_results, team_codes)
    outputs["thrombectomy_results.csv"] = tidy_results(
        mt_model.summary,
        group_summary(mt_model.trial_results, team_group, "group_n",
                      MT_METRICS, "onset_to_puncture_mins",
                      "thrombectomy_pct", MT_SCENARIOS),
        mt_model.team_results, team_codes)

    # Team parameters as simulated, in readable units. Only parameters used by
    # the model are saved; per-team counts below MIN_ADMISSIONS do not occur
    # (admissions >= 100), and small counts such as LVO numbers are dropped.
    p = params_model
    outputs["thrombolysis_parameters.csv"] = pd.DataFrame({
        "stroke_team": p.index.map(team_codes),
        "mt_centre": mt_params["mt_centre"].reindex(p.index),
        "admissions": p["admissions"].astype(int),
        "all_admissions": all_arrivals.reindex(p.index).astype(int),
        "onset_known_pct": p["onset_known"] * 100,
        "arrival_within_4hrs_pct": p["known_arrival_within_4hrs"] * 100,
        "onset_to_arrival_median": np.exp(p["onset_arrival_mins_mu"]),
        "scan_within_4hrs_pct": p["scan_within_4_hrs"] * 100,
        "arrival_to_scan_median": np.exp(p["arrival_scan_arrival_mins_mu"]),
        "thrombolysis_if_scanned_in_time_pct": p["eligible"] * 100,
        "scan_to_thrombolysis_median": np.exp(p["scan_needle_mins_mu"]),
        "benchmark_ratio": p["benchmark_ratio"],
    }).round(3)

    m = mt_model.params  # After the net delay cap, i.e. as simulated
    outputs["thrombectomy_parameters.csv"] = pd.DataFrame({
        "stroke_team": m.index.map(team_codes),
        "mt_centre": m["mt_centre"],
        "patients": m["group_n"].astype(int),
        "onset_known_pct": m["p_known"] * 100,
        "arrival_within_6hrs_pct": m["p_within_window"] * 100,
        "thrombectomy_pct": m["p_mt"] * 100,
        "thrombolysis_without_thrombectomy_pct": m["p_ivt_given_no_mt"] * 100,
        "arrival_to_puncture_median": np.exp(m["atp_mu"]),
        "arrival_to_puncture_from_team": m["atp_from_team"],
        # Net delay applies to IVT-only units only; blank for MT centres
        "net_delay": m["net_delay"].where(~m["mt_centre"]),
        "net_delay_from_team": m["net_delay_from_team"].where(~m["mt_centre"]),
    }).round(3)

    outputs["outlier_adjustments.csv"] = pd.concat([
        tidy_adjustments(thrombolysis_report, "thrombolysis", team_codes),
        tidy_adjustments(mt_report, "thrombectomy", team_codes)],
        ignore_index=True)

    for name, df in outputs.items():
        check_output(df, name, real_team_names)
        df.to_csv(OUTPUT_DIR / name, index=False)
        print(f"Saved {name} ({len(df)} rows)")

    # Settings and headline numbers for the page text. Plain Python types
    # only, so the file is valid JSON.
    ivt_only = mt_model.params.loc[~mt_model.params["mt_centre"]]
    info = {
        "created": date.today().isoformat(),
        "years": YEARS,
        "trials": TRIALS,
        "seed": SEED,
        "ambulance_only": LIMIT_TO_AMBULANCE,
        "min_admissions": MIN_ADMISSIONS,
        "selection_flow": flow.reset_index().to_dict(orient="records"),
        "admissions": int(len(data)),
        "all_admissions": int(all_arrivals.sum()),
        "stroke_teams": int(data["stroke_team"].nunique()),
        "iqr_multiplier": IQR_MULTIPLIER,
        "all_teams_label": ALL_TEAMS,
        "group_labels": {"mt_centre": GROUP_LABELS[True],
                         "ivt_only": GROUP_LABELS[False]},
        "thrombolysis": {
            "benchmark_teams": N_BENCHMARK_TEAMS,
            "benchmark_patients": int(benchmark.n_patients),
            "cv_auc_mean": float(cv_auc.mean()),
            "cv_auc_min": float(cv_auc.min()),
            "cv_auc_max": float(cv_auc.max()),
            "pooled_prop_lvo": float(model.pooled_prop_lvo),
            "speed_target_mins": model.speed_target_mins,
            "speed_scan_within_4hrs_pct": model.speed_scan_within_4hrs * 100,
            "onset_known_target_pct": float(
                params_model["onset_known"].quantile(model.onset_known_quantile)
                * 100),
            "ambo_saving_mins": model.ambo_saving_mins,
            "allowed_onset_to_needle": model.allowed_onset_to_needle,
            "values_pulled_in": int(len(thrombolysis_report)),
            "teams_pulled_in": int(thrombolysis_report["stroke_team"].nunique()),
        },
        "thrombectomy": {
            "patients": int(mt_params["group_n"].sum()),
            "eligible": int(mt_params["eligible_n"].sum()),
            "arrival_window_mins": MT_ARRIVAL_WINDOW,
            "mt_centres": int(mt_params["mt_centre"].sum()),
            "ivt_only_units": int((~mt_params["mt_centre"]).sum()),
            "mt_rate_mt_centres_pct": float(mt_pooled["mt_rate_mt_centres"] * 100),
            "mt_rate_target_pct": float(mt_model.mt_rate_target * 100),
            "onset_known_target_pct": float(mt_model.onset_target * 100),
            "net_delay_target_mins": float(mt_model.net_delay_target),
            "net_delay_pooled_mins": float(mt_pooled["net_delay_ivt_only"]),
            "median_atp_mt_centres": float(mt_pooled["median_atp_mt_centres"]),
            "median_atp_ivt_only": float(mt_pooled["median_atp_ivt_only"]),
            "ivt_given_mt_pct": (IVT_GIVEN_MT * 100 if IVT_GIVEN_MT is not None
                                 else float(mt_pooled["p_ivt_given_mt"] * 100)),
            "ivt_given_mt_own_teams": int(mt_params["ivt_given_mt_from_team"].sum()),
            "net_delay_fences": [float(low), float(high)],
            "ivt_only_with_own_net_delay": int(ivt_only["net_delay_from_team"].sum()),
            "values_pulled_in": int(len(mt_report)),
            "teams_pulled_in": int(mt_report["stroke_team"].nunique()),
        },
    }
    (OUTPUT_DIR / "pathway_info.json").write_text(json.dumps(info, indent=2))
    print("Saved pathway_info.json")


if __name__ == "__main__":
    main()
