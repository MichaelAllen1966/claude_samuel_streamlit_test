"""Load cleaned SSNAP data and select the population for pathway modelling."""

import pandas as pd

# Columns needed by the pathway simulation and the benchmark model
REQUIRED_COLUMNS = [
    'stroke_team',
    'year',
    'arrive_by_ambulance',
    'age',
    'onset_known',
    'precise_onset_known',
    'onset_during_sleep',
    'onset_to_arrival_time',
    'arrival_to_scan_time',
    'scan_to_thrombolysis_time',
    'infarction',
    'lvo',
    'stroke_severity',
    'prior_disability',
    'afib_anticoagulant',
    'thrombolysis',
    'onset_to_thrombolysis_time',
    # Thrombectomy fields
    'thrombectomy',
    'arrival_to_thrombectomy_time',
    'onset_to_thrombectomy_time',
    'transfer_used',
    'transfer_time',
    'thrombectomy_centre',
    'thrombectomy_centre_dynamic',
]


def load_and_select(data_file, limit_to_ambulance=True, years=None,
                    min_admissions=100):
    """
    Load cleaned SSNAP data and select the population to model.

    Steps (counts recorded at each step for a flow diagram):
    1. Load all records.
    2. Optionally keep only selected calendar years.
    3. Optionally keep only arrivals by ambulance.
    4. Keep only stroke teams with at least `min_admissions` records
       remaining after the steps above.

    Parameters
    ----------
    data_file : str or Path
        Path to `cleaned_data.csv`.
    limit_to_ambulance : bool
        Keep only patients arriving by ambulance (as in SAMueL-2).
    years : list of int or None
        Calendar years to keep. None keeps all years.
    min_admissions : int
        Minimum number of records for a stroke team to be modelled.

    Returns
    -------
    data : pd.DataFrame
        Selected records (required columns only).
    flow : pd.DataFrame
        Number of records and stroke teams after each step.
    """
    data = pd.read_csv(data_file, usecols=REQUIRED_COLUMNS, low_memory=False)
    flow = [_flow_row('All records', data)]

    if years is not None:
        data = data[data['year'].isin(years)]
        flow.append(_flow_row(f'Years {min(years)}-{max(years)}', data))

    if limit_to_ambulance:
        data = data[data['arrive_by_ambulance'] == 1]
        flow.append(_flow_row('Arrived by ambulance', data))

    data = data.groupby('stroke_team').filter(
        lambda x: len(x) >= min_admissions)
    flow.append(_flow_row(
        f'Stroke teams with at least {min_admissions} records', data))

    flow = pd.DataFrame(flow).set_index('step')
    return data.reset_index(drop=True), flow


def _flow_row(step, data):
    """Return record and stroke team counts for one selection step."""
    return {'step': step,
            'records': len(data),
            'stroke_teams': data['stroke_team'].nunique()}
