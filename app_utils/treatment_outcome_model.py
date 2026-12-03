"""Predictions from the treatment outcome model, in 30-minute time bands.

Shared by the Outcomes after treatment page (app_pages/treatment_outcomes.py)
and notebooks/03_treatment_outcome_model.ipynb, so the app shows exactly what
the notebook checks.

Why bands: a tree-based model changes its predictions in steps at its split
points, and some treatment times have few patients. Predictions at single
minutes can therefore rise and fall in ways that are not clinically meaningful.
Averaging over each 30-minute band smooths these steps, and reporting bands
rather than exact minutes avoids suggesting more precision than the data support.
"""

import numpy as np
import pandas as pd
import xgboost as xgb

BAND_MINUTES = 30
# Times averaged within a band: every 5 minutes, including both ends
BAND_OFFSETS = np.arange(0, BAND_MINUTES + 1, 5)
# Latest band starts shown. Thrombolysis is licensed up to 4.5 hours after
# onset; thrombectomy data thin out after about 12 hours.
LAST_THROMBOLYSIS_BAND = 240   # band 240-270 minutes
LAST_THROMBECTOMY_BAND = 690   # band 690-720 minutes


def band_start(minutes):
    """Start of the 30-minute band containing a time (for example 100 -> 90)."""
    return int(minutes // BAND_MINUTES * BAND_MINUTES)


def band_label(start):
    """Text label for a band, for example '90-120 min'."""
    return f"{start}–{start + BAND_MINUTES} min"


def align_times(patient, ivt_time, mt_time, assumed):
    """Copy of a patient with arrival and scan times consistent with treatment.

    The model learned that, for treated patients, onset-to-arrival and
    onset-to-treatment times go together. Holding arrival fixed while moving the
    treatment time would give combinations never seen in training (for example
    thrombolysis before the scan). So the scan is placed the assumed number of
    minutes before thrombolysis (or before thrombectomy, if thrombectomy only),
    arrival-to-scan time is kept (shortened if needed), and onset-to-arrival is
    the rest. Untreated patients are unchanged.
    """
    if ivt_time is None and mt_time is None:
        return patient
    if ivt_time is not None:
        scan = ivt_time - assumed["scan_to_thrombolysis"]
    else:
        scan = mt_time - assumed["scan_to_thrombectomy"]
    scan = max(float(scan), 0.0)
    aligned = dict(patient)
    aligned["arrival_to_scan_time"] = min(float(patient["arrival_to_scan_time"]), scan)
    aligned["onset_to_arrival_time"] = scan - aligned["arrival_to_scan_time"]
    return aligned


def predict_many(booster, info, patient, time_pairs):
    """Predicted probabilities [independent, dependent, dead] for one patient
    under several treatment scenarios.

    patient: dict of the model's patient features plus 'ethnicity' (a group name).
    time_pairs: list of (onset-to-thrombolysis, onset-to-thrombectomy) times in
    minutes, with None for a treatment not given. Untreated times are missing
    (NaN), as in training. If info includes 'assumed_minutes', arrival and scan
    times are aligned with each scenario's treatment times (see align_times).
    """
    assumed = info.get("assumed_minutes")
    rows = []
    for ivt, mt in time_pairs:
        p = align_times(patient, ivt, mt, assumed) if assumed else patient
        row = {f: float(p[f]) for f in info["patient_features"]}
        for group in info["ethnicities"]:
            row[f"ethnicity_{group}"] = 1.0 if p["ethnicity"] == group else 0.0
        row["thrombolysis"] = 0.0 if ivt is None else 1.0
        row["onset_to_thrombolysis_time"] = np.nan if ivt is None else float(ivt)
        row["thrombectomy"] = 0.0 if mt is None else 1.0
        row["onset_to_thrombectomy_time"] = np.nan if mt is None else float(mt)
        rows.append(row)
    X = pd.DataFrame(rows)[info["columns"]]   # Same column order as training
    return booster.predict(xgb.DMatrix(X))


def predict_banded(booster, info, patient, ivt_band=None, mt_band=None):
    """Mean predicted probabilities over every time in the given band(s).

    ivt_band, mt_band: band start times in minutes, or None if not given.
    With both treatments, every pair of times in the two bands is used, but
    thrombectomy is never placed before thrombolysis (it is moved to the
    thrombolysis time), matching the rule used in the app.
    """
    ivt_times = [None] if ivt_band is None else list(ivt_band + BAND_OFFSETS)
    mt_times = [None] if mt_band is None else list(mt_band + BAND_OFFSETS)
    pairs = [(i, m if (i is None or m is None) else max(m, i))
             for i in ivt_times for m in mt_times]
    return predict_many(booster, info, patient, pairs).mean(axis=0)


def time_curves(booster, info, patient, first_band, ivt_band_for_both,
                allow_thrombolysis=True, allow_thrombectomy=True, first_mt_band=None):
    """Banded probabilities by treatment time, for each treatment.

    first_band: earliest band start at which treatment is possible.
    first_mt_band: earliest thrombectomy band, if different from first_band.
    ivt_band_for_both: thrombolysis band used in the 'Both' curve, where the
    thrombectomy time varies (thrombectomy bands start no earlier than it).
    Returns a long DataFrame: treatment, band_start, band, minutes (band
    midpoint) and one probability column per outcome.
    """
    records = []

    def add(treatment, start, probs):
        records.append({"treatment": treatment, "band_start": start,
                        "band": band_label(start),
                        "minutes": start + BAND_MINUTES / 2,
                        **dict(zip(info["outcomes"], probs))})

    if allow_thrombolysis:
        for start in range(first_band, LAST_THROMBOLYSIS_BAND + 1, BAND_MINUTES):
            add("Thrombolysis only", start, predict_banded(booster, info, patient, ivt_band=start))
    if allow_thrombectomy:
        mt_first = first_band if first_mt_band is None else first_mt_band
        for start in range(mt_first, LAST_THROMBECTOMY_BAND + 1, BAND_MINUTES):
            add("Thrombectomy only", start, predict_banded(booster, info, patient, mt_band=start))
        if allow_thrombolysis and ivt_band_for_both is not None:
            for start in range(ivt_band_for_both, LAST_THROMBECTOMY_BAND + 1, BAND_MINUTES):
                add("Both", start, predict_banded(booster, info, patient,
                                                  ivt_band=ivt_band_for_both, mt_band=start))
    return pd.DataFrame(records)
