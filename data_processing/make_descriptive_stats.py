"""
Create descriptive statistics for the SAMueL-3 Streamlit app.

LOCAL USE ONLY. This script reads patient-level data from data/ (which is
never available to the app or to GitHub) and writes aggregated summary tables
to streamlit_data/. The Streamlit app reads the output files; it must never
import or run this script.

Run from the project root:
    python data_processing/make_descriptive_stats.py

Modelled on the "Descriptive statistics" page of the SAMueL-2 app
(https://stroke-predictions.streamlit.app/Descriptive_statistics), with
thrombectomy use and timings added.

Inputs (data/):
    cleaned_data.csv        Patient-level SSNAP data
    stroke_teams_2025.csv   Stroke team names and locations

Outputs (streamlit_data/):
    descriptive_stats.csv   One row per subset x year x group, where:
        subset      "all" = all admissions; "arrive_4hrs" = known onset and
                    arrival within 4 hours of onset ("limit to 4 hours").
        year        Each calendar year in YEARS (2023 to 2025), plus all of
                    them combined ("2023 to 2025").
        group       "All England & Wales", "All England", "All Wales", or a
                    stroke team (see group_type).
        Times are medians in minutes; other statistics are means, with
        percentages on a 0-100 scale.
        suppressed  Semicolon-separated names of statistics withheld in this
                    row because they are based on fewer than MIN_N patients.
                    Withheld values are blank; other blanks were not recorded.
    stroke_team_locations.csv   One row per stroke team in the data: location,
        country and thrombectomy role (no patient data).

Disclosure control: every statistic is suppressed (set to missing, and listed
in the "suppressed" column) if it is calculated from fewer than MIN_N patients. Output rows are groups of
patients, never individuals.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# File locations, relative to the project root (this script is in data_processing/)
ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = ROOT / "data" / "cleaned_data.csv"
TEAMS_FILE = ROOT / "data" / "stroke_teams_2025.csv"
OUTPUT_DIR = ROOT / "streamlit_data"
STATS_FILE = OUTPUT_DIR / "descriptive_stats.csv"
LOCATIONS_FILE = OUTPUT_DIR / "stroke_team_locations.csv"

MIN_N = 10  # Suppress any statistic based on fewer patients than this
YEARS = [2023, 2024, 2025]  # Recent years only, so the app reflects current practice
SUPPRESSED = "suppressed"  # Marker for withheld values, before they are blanked
# Group label and clinical thresholds
NATIONAL = "All England & Wales"
FOUR_HOURS = 240  # minutes
AGE_80_PLUS = 80  # Age is recorded as 5-year band midpoints (82.5 = 80-84)

# Identifying (non-statistic) columns in the statistics output
ID_COLUMNS = ["subset", "year", "group_type", "group", "country"]


# ---------------------------------------------------------------------------
# Small-number-safe summary functions
# ---------------------------------------------------------------------------

def _summary(values, func):
    """Apply func to non-missing values: missing if there are none,
    SUPPRESSED if there are fewer than MIN_N."""
    # Missing values are excluded from every statistic
    values = values.dropna()
    if len(values) == 0:
        return np.nan
    # Too few patients to publish safely: mark as withheld
    if len(values) < MIN_N:
        return SUPPRESSED
    return func(values)


def pct(values):
    """Percentage of 1s in a 0/1 series, ignoring missing values."""
    return _summary(values, lambda v: 100 * v.mean())


def mean(values):
    """Mean, ignoring missing values."""
    return _summary(values, lambda v: v.mean())


def quantile(values, q):
    """Quantile (e.g. 0.5 = median), ignoring missing values."""
    return _summary(values, lambda v: v.quantile(q))


def count(n):
    """A count of patients, suppressed if below MIN_N."""
    return n if n >= MIN_N else SUPPRESSED


def median(values):
    return quantile(values, 0.5)


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def load_teams(path=TEAMS_FILE):
    """Stroke team names and locations."""
    # Rename SSNAP team-table columns to the names used in this project
    teams = pd.read_csv(path).rename(columns={
        "SSNAP name": "stroke_team",
        "Country": "country",
        "Hospital_City": "city",
        "lat": "latitude",
        "long": "longitude",
        "Use_MT": "thrombectomy_centre",
        "MT_transfer_unit": "mt_transfer_unit",
    })
    return teams[["stroke_team", "city", "country", "latitude",
                  "longitude", "thrombectomy_centre", "mt_transfer_unit"]]


def add_derived_columns(df):
    """Add 0/1 indicator columns used in the summaries (missing kept as NaN)."""
    df = df.copy()

    # Age is in 5-year bands (mid-points), so >= 80 selects the 80-84 band and above
    df["age_80_plus"] = (df["age"] >= AGE_80_PLUS).astype(float)

    # Arrival within 4 hours of known onset. Denominator is all admissions:
    # patients with unknown onset count as not arriving within 4 hours.
    df["arrive_within_4hrs"] = (
        (df["onset_known"] == 1) & (df["onset_to_arrival_time"] <= FOUR_HOURS)
    ).astype(float)

    df["scan_within_4hrs"] = (df["arrival_to_scan_time"] <= FOUR_HOURS).astype(float)

    # Modified Rankin Scale (mRS) before stroke and at discharge
    df["prestroke_mrs_0_2"] = (df["prior_disability"] <= 2).astype(float)
    # Keep discharge indicators missing where discharge mRS is missing, so those
    # patients are left out of the denominator rather than counted as 0
    discharge_known = df["discharge_disability"].notna()
    df["discharge_mrs_0_2"] = (df["discharge_disability"] <= 2).where(
        discharge_known).astype(float)
    df["discharge_mrs_5_6"] = (df["discharge_disability"] >= 5).where(
        discharge_known).astype(float)
    # Change in mRS from before the stroke to discharge (positive = more disabled)
    df["increased_disability"] = df["discharge_disability"] - df["prior_disability"]

    return df


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------

def summarise(g):
    """Summary statistics for one group of admissions."""
    n = len(g)
    # Subgroups used as denominators for some rates and times
    infarction = g[g["infarction"] == 1]
    infarction_4hrs = infarction[infarction["arrive_within_4hrs"] == 1]
    lvo = g[g["lvo"] == 1]
    ivt = g[g["thrombolysis"] == 1]
    mt = g[g["thrombectomy"] == 1]

    return {
        # Counts (n_infarction is the denominator for infarction-based funnel plots)
        "admissions": count(n),
        "n_infarction": count(len(infarction)),  # Denominator for funnel plots

        # Patient characteristics
        "mean_age": mean(g["age"]),
        "pct_age_80_plus": pct(g["age_80_plus"]),
        "pct_male": pct(g["male"]),
        "pct_infarction": pct(g["infarction"]),
        "mean_nihss": mean(g["stroke_severity"]),
        "median_nihss": median(g["stroke_severity"]),
        "pct_af_anticoagulant": pct(g["afib_anticoagulant"]),
        "mean_prestroke_mrs": mean(g["prior_disability"]),
        "pct_prestroke_mrs_0_2": pct(g["prestroke_mrs_0_2"]),

        # Onset and arrival
        "pct_onset_known": pct(g["onset_known"]),
        "pct_precise_onset_known": pct(g["precise_onset_known"]),
        "pct_onset_during_sleep": pct(g["onset_during_sleep"]),
        "pct_arrive_by_ambulance": pct(g["arrive_by_ambulance"]),
        "pct_arrive_within_4hrs": pct(g["arrive_within_4hrs"]),
        "median_onset_to_arrival": median(g["onset_to_arrival_time"]),
        "median_call_to_ambulance_arrival": median(g["call_to_ambulance_arrival_time"]),
        "median_ambulance_on_scene": median(g["ambulance_on_scene_time"]),
        "median_ambulance_travel_to_hospital": median(g["ambulance_travel_to_hospital_time"]),
        "median_ambulance_wait_at_hospital": median(g["ambulance_wait_time_at_hospital"]),

        # Scan
        "median_arrival_to_scan": median(g["arrival_to_scan_time"]),
        "pct_scan_within_4hrs": pct(g["scan_within_4hrs"]),
        "pct_perfusion_imaging": pct(g["perfusion_imaging_used"]),

        # Thrombolysis (IVT)
        "pct_thrombolysis": pct(g["thrombolysis"]),
        "pct_thrombolysis_infarction": pct(infarction["thrombolysis"]),
        "pct_thrombolysis_infarction_4hrs": pct(infarction_4hrs["thrombolysis"]),
        "median_scan_to_thrombolysis": median(ivt["scan_to_thrombolysis_time"]),
        "median_arrival_to_thrombolysis": median(ivt["arrival_to_thrombolysis_time"]),
        "q25_arrival_to_thrombolysis": quantile(ivt["arrival_to_thrombolysis_time"], 0.25),
        "q75_arrival_to_thrombolysis": quantile(ivt["arrival_to_thrombolysis_time"], 0.75),
        "median_onset_to_thrombolysis": median(ivt["onset_to_thrombolysis_time"]),
        "pct_thrombolysis_haemorrhage": pct(ivt["thrombolysis_induced_haemorrhage"]),

        # Thrombectomy (MT)
        "pct_thrombectomy": pct(g["thrombectomy"]),
        "pct_thrombectomy_infarction": pct(infarction["thrombectomy"]),
        "pct_thrombectomy_lvo": pct(lvo["thrombectomy"]),
        "pct_thrombectomy_transferred": pct(mt["transfer_used"]),
        "median_arrival_to_thrombectomy_referral": median(
            mt["arrival_to_thrombectomy_referral_time"]),
        "median_arrival_to_thrombectomy": median(mt["arrival_to_thrombectomy_time"]),
        "q25_arrival_to_thrombectomy": quantile(mt["arrival_to_thrombectomy_time"], 0.25),
        "q75_arrival_to_thrombectomy": quantile(mt["arrival_to_thrombectomy_time"], 0.75),
        "median_onset_to_thrombectomy": median(mt["onset_to_thrombectomy_time"]),
        "median_transfer_time": median(mt["transfer_time"]),

        # Outcomes
        "pct_death": pct(g["death"]),
        "mean_discharge_mrs": mean(g["discharge_disability"]),
        "mean_increased_disability": mean(g["increased_disability"]),
        "pct_discharge_mrs_0_2": pct(g["discharge_mrs_0_2"]),
        "pct_discharge_mrs_5_6": pct(g["discharge_mrs_5_6"]),
        "median_length_of_stay": median(g["length_of_stay"]),
    }


def blank_suppressed(stats):
    """Replace SUPPRESSED markers with missing values, and list them."""
    suppressed = [k for k, v in stats.items() if isinstance(v, str) and v == SUPPRESSED]
    # Blank withheld values so they cannot be read from the output
    for k in suppressed:
        stats[k] = np.nan
    stats["suppressed"] = ";".join(suppressed)
    return stats


def patient_groups(df):
    """Yield (group_type, group, country, admissions) for one year."""
    # National, then each country, then each stroke team
    yield "national", NATIONAL, None, df
    for country, d in df.groupby("country"):
        yield "country", f"All {country}", country, d
    for team, d in df.groupby("stroke_team"):
        yield "team", team, d["country"].iloc[0], d


def build_rows(df, subset):
    """Summaries for every group, for all years combined and each year."""
    # Label for all years combined, e.g. 2020 to 2025
    all_years = f"{df['year'].min()} to {df['year'].max()}"
    year_groups = [(all_years, df)] + [
        (str(year), df_year) for year, df_year in df.groupby("year")]

    rows = []
    # Summarise every group, for all years combined and for each year
    for year_label, df_year in year_groups:
        for group_type, group, country, d in patient_groups(df_year):
            rows.append({"subset": subset, "year": year_label,
                         "group_type": group_type, "group": group,
                         "country": country,
                         **blank_suppressed(summarise(d))})
    return rows


def build_table(df):
    """Summaries for all admissions and for arrivals within 4 hours."""
    # The 4-hour subset supports the app's "limit to arrival within 4 hours" toggle
    subsets = {
        "all": df,
        "arrive_4hrs": df[df["arrive_within_4hrs"] == 1],
    }
    rows = []
    for subset, df_subset in subsets.items():
        rows.extend(build_rows(df_subset, subset))

    table = pd.DataFrame(rows)
    stat_columns = [c for c in table.columns if c not in ID_COLUMNS + ["suppressed"]]
    # Round statistics only (not identifiers or the suppressed list)
    table[stat_columns] = table[stat_columns].round(1)
    return table


# ---------------------------------------------------------------------------
# Checks before saving to the public streamlit_data/ folder
# ---------------------------------------------------------------------------

def check_no_patient_data(table, patient_columns):
    """Stop if the output could contain individual patient data."""
    # One row per subset, year and group: never one row per patient
    assert not table.duplicated(["subset", "year", "group"]).any(), \
        "Duplicate groups"
    # Published counts must meet the small-number threshold
    for col in ["admissions", "n_infarction"]:
        assert (table[col].dropna() >= MIN_N).all(), f"{col} below MIN_N"
    # No patient-level column may be copied into the output
    leaked = (set(patient_columns) - set(ID_COLUMNS)) & set(table.columns)
    assert not leaked, f"Patient-level columns in output: {leaked}"


def main():
    # Load patient-level data (local only) and the stroke team look-up
    df = pd.read_csv(INPUT_FILE, low_memory=False)
    patient_columns = list(df.columns)
    # Keep recent years only, so statistics describe current practice
    df = df[df["year"].isin(YEARS)]
    assert len(df) > 0, f"No admissions in {YEARS}"
    teams = load_teams()

    # Every team in the patient data must have a location and country
    missing = set(df["stroke_team"]) - set(teams["stroke_team"])
    assert not missing, f"Teams missing from {TEAMS_FILE.name}: {missing}"
    teams = teams[teams["stroke_team"].isin(df["stroke_team"])]

    # Add country to each admission, for the country-level groups
    df = df.merge(teams[["stroke_team", "country"]],
                  on="stroke_team", how="left")
    df = add_derived_columns(df)

    # Summarise, then check for patient-level data before anything is saved
    table = build_table(df)
    check_no_patient_data(table, patient_columns)

    # Save the aggregated outputs used by the app
    OUTPUT_DIR.mkdir(exist_ok=True)
    table.to_csv(STATS_FILE, index=False)
    teams.to_csv(LOCATIONS_FILE, index=False)
    print(f"Saved {len(table)} rows x {table.shape[1]} columns to {STATS_FILE}")
    print(f"Saved {len(teams)} teams to {LOCATIONS_FILE}")


if __name__ == "__main__":
    main()
