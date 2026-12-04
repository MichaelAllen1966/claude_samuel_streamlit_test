"""
Summarise each stroke team's pathway for the pathway simulation.

Follows `CalculateSimParameters` in the SAMueL-2 demo, with one addition:
the proportion of thrombolysed patients with a large vessel occlusion (LVO),
which the stroke-outcome model needs.
"""

import numpy as np
import pandas as pd

ARRIVAL_WINDOW_MINS = 240      # Arrival within 4 hours of known onset
SCAN_WINDOW_MINS = 240         # Onset-to-scan within 4 hours


def calculate_sim_parameters(data):
    """
    Calculate pathway parameters for each stroke team.

    For each stroke team returns:

    * admissions: number of records
    * thrombolysis_rate: proportion of all records given thrombolysis
    * onset_known: proportion with known stroke onset time
    * known_arrival_within_4hrs: of those with known onset, proportion
      arriving within 4 hours
    * age_80_plus: of those arriving within 4 hours of known onset,
      proportion aged 80 or over
    * onset_arrival_mins_mu / _sigma: of those arriving within 4 hours,
      mean / SD of ln(onset-to-arrival minutes)
    * scan_within_4_hrs: of those arriving within 4 hours, proportion
      scanned within 4 hours of arrival
    * arrival_scan_arrival_mins_mu / _sigma: of those scanned within
      4 hours of arrival, mean / SD of ln(arrival-to-scan minutes)
    * onset_scan_4_hrs: proportion of the above with onset-to-scan within
      4 hours
    * eligible: of those with onset-to-scan within 4 hours, proportion
      given thrombolysis (the team's decision rate)
    * scan_needle_mins_mu / _sigma: of those thrombolysed, mean / SD of
      ln(scan-to-thrombolysis minutes)
    * thrombolysed_n: number thrombolysed after onset-to-scan within 4 hours
    * lvo_n / lvo_known_n: of the above, number with LVO / with LVO status
      recorded
    * prop_lvo_thrombolysed: lvo_n / lvo_known_n (NaN if none recorded)

    Times of zero or less are excluded from log-normal fits, as in
    SAMueL-2.

    Parameters
    ----------
    data : pd.DataFrame
        Selected records from `load_and_select`.

    Returns
    -------
    pd.DataFrame indexed by stroke_team.
    """
    rows = []
    for team, df in data.groupby('stroke_team'):
        row = {'stroke_team': team,
               'admissions': len(df),
               'thrombolysis_rate': df['thrombolysis'].mean(),
               'onset_known': df['onset_known'].mean()}

        # Known onset, arriving within 4 hours
        df = df[df['onset_known'] == 1]
        mask = df['onset_to_arrival_time'] <= ARRIVAL_WINDOW_MINS
        row['known_arrival_within_4hrs'] = mask.mean()
        df = df[mask]
        row['age_80_plus'] = (df['age'] >= 80).mean()

        df = df[df['onset_to_arrival_time'] > 0]
        ln_time = np.log(df['onset_to_arrival_time'])
        row['onset_arrival_mins_mu'] = ln_time.mean()
        row['onset_arrival_mins_sigma'] = ln_time.std()

        # Scanned within 4 hours of arrival
        df = df[df['arrival_to_scan_time'] > 0]
        mask = df['arrival_to_scan_time'] <= SCAN_WINDOW_MINS
        row['scan_within_4_hrs'] = mask.mean()
        df = df[mask]
        ln_time = np.log(df['arrival_to_scan_time'])
        row['arrival_scan_arrival_mins_mu'] = ln_time.mean()
        row['arrival_scan_arrival_mins_sigma'] = ln_time.std()

        # Onset-to-scan within 4 hours
        mask = (df['onset_to_arrival_time'] +
                df['arrival_to_scan_time']) <= SCAN_WINDOW_MINS
        row['onset_scan_4_hrs'] = mask.mean()
        df = df[mask]
        row['eligible'] = df['thrombolysis'].mean()

        # Scan-to-needle for those thrombolysed
        treated = df[df['thrombolysis'] == 1]
        scan_needle = treated['scan_to_thrombolysis_time']
        ln_time = np.log(scan_needle[scan_needle > 0])
        row['scan_needle_mins_mu'] = ln_time.mean()
        row['scan_needle_mins_sigma'] = ln_time.std()

        # LVO among thrombolysed (for outcome model)
        row['thrombolysed_n'] = len(treated)
        row['lvo_known_n'] = treated['lvo'].notna().sum()
        row['lvo_n'] = (treated['lvo'] == 1).sum()
        rows.append(row)

    params = pd.DataFrame(rows).set_index('stroke_team').sort_index()
    params['prop_lvo_thrombolysed'] = (
        params['lvo_n'] / params['lvo_known_n'].replace(0, np.nan))
    return params
