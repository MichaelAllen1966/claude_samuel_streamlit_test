"""Definitions of the descriptive statistics shown in the app.

Single source for labels, number formats, sections and plain-language
definitions. Used by app_pages/descriptive_stats.py for its tables, charts and
downloadable data dictionary. Column names match
streamlit_data/descriptive_stats.csv, made by
data_processing/make_descriptive_stats.py.
"""

from dataclasses import dataclass

import pandas as pd

NATIONAL = "All England & Wales"
MIN_N = 10  # Must match MIN_N in data_processing/make_descriptive_stats.py


# One statistic shown in the app: its CSV column, display label, number
# format, table section and plain-language definition
@dataclass(frozen=True)
class Stat:
    column: str
    label: str
    fmt: str  # "count", "pct", "num0", "num1" or "num2"
    section: str
    definition: str
    headline: bool = False
    iqr: tuple[str, str] | None = None  # Quartile columns shown with a median


# Order of the section tabs in the results table
SECTIONS = ["Patients", "Onset and arrival", "Ambulance", "Scan", "Thrombolysis",
            "Thrombectomy", "Outcomes"]

# All statistics, in display order. headline=True also puts a statistic in the
# Headline tab; iqr names quartile columns shown in brackets after a median.
STATS = [
    # Patients
    Stat("admissions", "Admissions", "count", "Patients",
         "Number of stroke admissions.", headline=True),
    Stat("n_infarction", "Admissions with infarction", "count", "Patients",
         "Number of admissions with infarction (ischaemic stroke)."),
    Stat("mean_age", "Average age", "num1", "Patients",
         "Mean age in years. Age is recorded in 5-year bands, so band "
         "mid-points are used.", headline=True),
    Stat("pct_age_80_plus", "% Aged 80+", "pct", "Patients",
         "Percentage aged 80 or over."),
    Stat("pct_male", "% Male", "pct", "Patients", "Percentage male."),
    Stat("pct_infarction", "% Infarction", "pct", "Patients",
         "Percentage with infarction (ischaemic stroke) rather than haemorrhage."),
    Stat("mean_nihss", "Stroke severity (mean NIHSS)", "num1", "Patients",
         "Mean National Institutes of Health Stroke Scale score on arrival "
         "(0-42; higher is more severe).", headline=True),
    Stat("median_nihss", "Stroke severity (median NIHSS)", "num0", "Patients",
         "Median NIHSS score on arrival."),
    Stat("pct_af_anticoagulant", "% AF anticoagulants", "pct", "Patients",
         "Percentage of all admissions with atrial fibrillation who were taking "
         "an anticoagulant before the stroke."),
    Stat("mean_prestroke_mrs", "Average pre-stroke disability (mRS)", "num2",
         "Patients",
         "Mean modified Rankin Scale before the stroke (0 = no symptoms, "
         "5 = severe disability)."),
    Stat("pct_prestroke_mrs_0_2", "% Pre-stroke mRS 0-2", "pct", "Patients",
         "Percentage independent before the stroke (mRS 0-2)."),

    # Onset and arrival
    Stat("pct_onset_known", "% Onset known", "pct", "Onset and arrival",
         "Percentage with a known (precise or best-estimate) time of stroke onset."),
    Stat("pct_precise_onset_known", "% Precise onset known", "pct",
         "Onset and arrival", "Percentage with a precisely known onset time."),
    Stat("pct_onset_during_sleep", "% Onset during sleep", "pct",
         "Onset and arrival", "Percentage whose stroke began during sleep."),
    Stat("pct_arrive_by_ambulance", "% Arrive by ambulance", "pct",
         "Onset and arrival", "Percentage arriving by ambulance."),
    Stat("pct_arrive_within_4hrs", "% Arrive within 4 hours of known onset", "pct",
         "Onset and arrival",
         "Percentage of all admissions arriving within 4 hours of known onset. "
         "Patients with unknown onset count as not arriving within 4 hours.",
         headline=True),
    Stat("median_onset_to_arrival", "Onset-to-arrival time (minutes)", "num0",
         "Onset and arrival",
         "Median time from stroke onset to arrival, for patients with known onset."),

    # Ambulance
    Stat("median_call_to_ambulance_arrival", "Call-to-ambulance arrival (minutes)",
         "num0", "Ambulance",
         "Median time from the 999 call to the ambulance arriving, for patients "
         "with linked ambulance records."),
    Stat("median_ambulance_on_scene", "Ambulance time on scene (minutes)", "num0",
         "Ambulance", "Median time the ambulance crew spent on scene."),
    Stat("median_ambulance_travel_to_hospital",
         "Ambulance travel to hospital (minutes)", "num0", "Ambulance",
         "Median ambulance travel time from scene to hospital."),
    Stat("median_ambulance_wait_at_hospital", "Ambulance wait at hospital (minutes)",
         "num0", "Ambulance",
         "Median time from the ambulance arriving at hospital to patient handover."),

    # Scan
    Stat("median_arrival_to_scan", "Arrival-to-scan time (minutes)", "num0", "Scan",
         "Median time from arrival to first brain scan.", headline=True),
    Stat("pct_scan_within_4hrs", "% Scanned within 4 hours of arrival", "pct", "Scan",
         "Percentage scanned within 4 hours of arrival."),
    Stat("pct_perfusion_imaging", "% Perfusion imaging used", "pct", "Scan",
         "Percentage who had perfusion imaging."),

    # Thrombolysis
    Stat("pct_thrombolysis", "% Thrombolysis (all admissions)", "pct", "Thrombolysis",
         "Percentage of all admissions given thrombolysis (clot-dissolving drug).",
         headline=True),
    Stat("pct_thrombolysis_infarction", "% Thrombolysis (infarctions)", "pct",
         "Thrombolysis",
         "Percentage of admissions with infarction given thrombolysis."),
    Stat("pct_thrombolysis_infarction_4hrs",
         "% Thrombolysis (infarctions arriving within 4 hours)", "pct", "Thrombolysis",
         "Percentage of admissions with infarction, arriving within 4 hours of "
         "known onset, given thrombolysis."),
    Stat("median_scan_to_thrombolysis", "Scan-to-thrombolysis time (minutes)", "num0",
         "Thrombolysis",
         "Median time from first brain scan to thrombolysis."),
    Stat("median_arrival_to_thrombolysis",
         "Arrival-to-thrombolysis time (minutes): median (IQR)", "num0",
         "Thrombolysis",
         "Door-to-needle time: median time from arrival to thrombolysis, with the "
         "interquartile range (middle 50% of patients) in brackets.",
         headline=True,
         iqr=("q25_arrival_to_thrombolysis", "q75_arrival_to_thrombolysis")),
    Stat("median_onset_to_thrombolysis", "Onset-to-thrombolysis time (minutes)",
         "num0", "Thrombolysis",
         "Median time from stroke onset to thrombolysis."),
    Stat("pct_thrombolysis_haemorrhage", "% Haemorrhage after thrombolysis", "pct",
         "Thrombolysis",
         "Percentage of thrombolysed patients with bleeding in the brain caused "
         "by thrombolysis."),

    # Thrombectomy
    Stat("pct_thrombectomy", "% Thrombectomy (all admissions)", "pct", "Thrombectomy",
         "Percentage of all admissions given thrombectomy (mechanical clot "
         "removal), at the admitting hospital or after transfer.", headline=True),
    Stat("pct_thrombectomy_infarction", "% Thrombectomy (infarctions)", "pct",
         "Thrombectomy",
         "Percentage of admissions with infarction given thrombectomy."),
    Stat("pct_thrombectomy_lvo", "% Thrombectomy (recorded large vessel occlusion)",
         "pct", "Thrombectomy",
         "Percentage of patients with a recorded large vessel occlusion given "
         "thrombectomy. Occlusion status is recorded for only about 1 in 5 "
         "patients, so interpret with care."),
    Stat("pct_thrombectomy_transferred", "% Thrombectomy with inter-hospital transfer",
         "pct", "Thrombectomy",
         "Percentage of thrombectomy patients transferred to another hospital for "
         "the procedure.", headline=True),
    Stat("median_arrival_to_thrombectomy_referral",
         "Arrival-to-thrombectomy referral (minutes)", "num0", "Thrombectomy",
         "Median time from arrival to referral for thrombectomy."),
    Stat("median_arrival_to_thrombectomy",
         "Arrival-to-thrombectomy time (minutes): median (IQR)", "num0",
         "Thrombectomy",
         "Door-to-groin time: median time from arrival at the admitting hospital "
         "to thrombectomy, including any transfer, with the interquartile range "
         "(middle 50% of patients) in brackets.",
         headline=True,
         iqr=("q25_arrival_to_thrombectomy", "q75_arrival_to_thrombectomy")),
    Stat("median_onset_to_thrombectomy", "Onset-to-thrombectomy time (minutes)",
         "num0", "Thrombectomy", "Median time from stroke onset to thrombectomy."),
    Stat("median_transfer_time", "Inter-hospital transfer time (minutes)", "num0",
         "Thrombectomy",
         "Median recorded transfer time for patients transferred for thrombectomy."),

    # Outcomes
    Stat("pct_death", "% Death", "pct", "Outcomes",
         "Percentage who died before discharge."),
    Stat("mean_discharge_mrs", "Average discharge disability (mRS)", "num2",
         "Outcomes",
         "Mean modified Rankin Scale at discharge (0 = no symptoms, 6 = death)."),
    Stat("mean_increased_disability", "Increased disability due to stroke (mRS)",
         "num2", "Outcomes",
         "Mean increase in mRS from before the stroke to discharge."),
    Stat("pct_discharge_mrs_0_2", "% Discharge mRS 0-2", "pct", "Outcomes",
         "Percentage independent at discharge (mRS 0-2).", headline=True),
    Stat("pct_discharge_mrs_5_6", "% Discharge mRS 5-6", "pct", "Outcomes",
         "Percentage with severe disability or death at discharge (mRS 5-6)."),
    Stat("median_length_of_stay", "Length of stay (days)", "num0", "Outcomes",
         "Median length of stay in stroke care."),
]
# Look-ups used by the page
STAT_BY_COLUMN = {s.column: s for s in STATS}
HEADLINE_STATS = [s for s in STATS if s.headline]

# Rates shown as funnel plots: rate column -> denominator column
FUNNEL_RATES = {
    "pct_thrombolysis": "admissions",
    "pct_thrombolysis_infarction": "n_infarction",
    "pct_thrombectomy": "admissions",
    "pct_thrombectomy_infarction": "n_infarction",
}

# Default measures for the team comparison strip plots
STRIP_DEFAULT = [
    "pct_arrive_within_4hrs",
    "median_arrival_to_scan",
    "pct_thrombolysis",
    "median_scan_to_thrombolysis",
    "median_arrival_to_thrombolysis",
    "pct_thrombectomy",
    "median_arrival_to_thrombectomy",
]

# Columns in descriptive_stats.csv that are not statistics in STATS
ID_COLUMNS = [
    ("subset", '"all" = all admissions; "arrive_4hrs" = patients with known '
               "onset who arrived within 4 hours of onset."),
    ("year", 'Calendar year of admission, or all years combined '
             '(e.g. "2020 to 2025").'),
    ("group_type", '"national", "country" or "team".'),
    ("group", '"All England & Wales", "All England", "All Wales", or the SSNAP '
              "stroke team name."),
    ("country", "Country of the group (blank for England & Wales combined)."),
]
QUARTILE_COLUMNS = {
    "q25_arrival_to_thrombolysis": "Lower quartile of arrival-to-thrombolysis "
                                   "time (minutes).",
    "q75_arrival_to_thrombolysis": "Upper quartile of arrival-to-thrombolysis "
                                   "time (minutes).",
    "q25_arrival_to_thrombectomy": "Lower quartile of arrival-to-thrombectomy "
                                   "time (minutes).",
    "q75_arrival_to_thrombectomy": "Upper quartile of arrival-to-thrombectomy "
                                   "time (minutes).",
}
SUPPRESSED_DEFINITION = (
    f"Statistics in this row withheld because they are based on fewer than "
    f"{MIN_N} patients (semicolon-separated column names). Withheld values are "
    f"blank; other blank values were not recorded."
)

FORMAT_DESCRIPTIONS = {
    "count": "Count",
    "pct": "Percentage (0-100)",
    "num0": "Number",
    "num1": "Number",
    "num2": "Number",
}


def data_dictionary():
    """One row per column of descriptive_stats.csv, in file order."""
    # Identifier columns first, then each statistic (followed by its quartiles),
    # then the suppressed list: the same order as descriptive_stats.csv
    rows = [{"column": c, "label": "", "section": "Identifier",
             "format": "Text", "definition": d} for c, d in ID_COLUMNS]
    for s in STATS:
        rows.append({"column": s.column, "label": s.label, "section": s.section,
                     "format": FORMAT_DESCRIPTIONS[s.fmt],
                     "definition": s.definition})
        for q in s.iqr or ():
            rows.append({"column": q, "label": "", "section": s.section,
                         "format": "Number", "definition": QUARTILE_COLUMNS[q]})
    rows.append({"column": "suppressed", "label": "", "section": "Disclosure control",
                 "format": "Text", "definition": SUPPRESSED_DEFINITION})
    return pd.DataFrame(rows)
