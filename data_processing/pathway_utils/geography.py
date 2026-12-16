"""Expected inter-hospital transfer times from the geography tables."""

import pandas as pd


def load_expected_transfer_times(hospitals_file, travel_time_file,
                                 stroke_teams):
    """
    Expected road travel time from each stroke team's unit to its
    thrombectomy transfer unit.

    Parameters
    ----------
    hospitals_file : str or Path
        `stroke_hospitals_2025.csv` (columns 'SSNAP name', 'Postcode',
        'MT_transfer_postcode').
    travel_time_file : str or Path
        `inter_hospital_pivoted_time_google_tues11am.csv`: travel
        time matrix (minutes; Google, Tuesday 11am) with rows
        'from_postcode' and one column per destination postcode.
    stroke_teams : iterable of str
        Stroke teams to look up (as in the SSNAP data).

    Returns
    -------
    transfer : pd.DataFrame indexed by stroke_team with columns postcode,
        mt_transfer_postcode, transfer_mins (NaN where not found).
    unmatched : list of stroke teams with no transfer time.
    """
    hospitals = pd.read_csv(hospitals_file)
    hospitals = hospitals.drop_duplicates('SSNAP name').set_index('SSNAP name')
    times = pd.read_csv(travel_time_file, index_col='from_postcode')

    transfer = pd.DataFrame(index=pd.Index(sorted(stroke_teams),
                                           name='stroke_team'))
    transfer['postcode'] = hospitals['Postcode'].reindex(transfer.index)
    transfer['mt_transfer_postcode'] = (
        hospitals['MT_transfer_postcode'].reindex(transfer.index))

    def lookup(row):
        try:
            return float(times.loc[row['postcode'],
                                   row['mt_transfer_postcode']])
        except (KeyError, TypeError, ValueError):
            return float('nan')

    transfer['transfer_mins'] = transfer.apply(lookup, axis=1)
    unmatched = list(transfer.index[transfer['transfer_mins'].isna()])
    return transfer, unmatched
