"""
Pull outlying stroke team parameters in to the Tukey fences (1.5 x IQR).

Added for the app (not in the original SAMueL-3 notebook, which capped only
the thrombectomy net delay). A few teams have extreme pathway parameters,
usually because of small numbers or recording problems at that team (for
example a median arrival-to-scan time far from every other team's). Simulating
those values as they stand would let one or two teams dominate the scenario
results and could show improbable figures for a named (if anonymised) team.

Each parameter is limited to the Tukey fences of its distribution across
teams: lower quartile - k x IQR and upper quartile + k x IQR, with k = 1.5 by
default (the usual boxplot rule). Values inside the fences are unchanged, so
most teams are unaffected; outlying values are moved to the nearest fence
rather than removed, so every team stays in the model. Every change is
recorded so the app can label the teams and values affected.
"""

import numpy as np
import pandas as pd


def pull_in_outliers(params, columns, k=1.5, groups=None, use=None):
    """
    Limit each column of team parameters to its Tukey fences.

    Parameters
    ----------
    params : pd.DataFrame
        One row per stroke team (indexed by stroke_team).
    columns : list of str
        Parameter columns to check.
    k : float
        Fence multiplier (1.5 = standard Tukey fences).
    groups : pd.Series or None
        Optional grouping of teams (e.g. thrombectomy centre or not). Fences
        are then calculated, and applied, within each group separately,
        because some parameters differ by design between groups (for example
        thrombectomy rates at thrombectomy centres and at IVT-only units), so
        a value typical of one group should not be called an outlier because
        it is unusual for the other.
    use : dict of {column: pd.Series of bool} or None
        For a column listed here, only teams flagged True are used to set the
        fences and can be adjusted. Used where some teams have a pooled
        (national) value instead of their own estimate: pooled values are not
        team data, so they should neither shape the fences nor be changed.

    Returns
    -------
    adjusted : pd.DataFrame
        Copy of params with outlying values moved to the fences.
    report : pd.DataFrame
        One row per value changed: stroke_team, parameter, group, original,
        adjusted, low_fence, high_fence.
    """
    adjusted = params.copy()
    # A single group covering every team when no grouping is given, so the
    # same loop handles both cases
    if groups is None:
        groups = pd.Series('all', index=params.index)
    use = use or {}
    changes = []

    for column in columns:
        eligible = use.get(column, pd.Series(True, index=params.index))
        eligible = eligible.reindex(params.index).fillna(False).astype(bool)
        for group in groups.unique():
            in_group = (groups == group) & eligible
            values = params.loc[in_group, column].dropna()
            # Quartiles from fewer than four teams are not meaningful, so such
            # groups are left alone rather than adjusted on weak evidence
            if len(values) < 4:
                continue
            q1, q3 = values.quantile(0.25), values.quantile(0.75)
            low, high = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
            clipped = values.clip(low, high)
            changed = clipped.index[~np.isclose(clipped, values)]
            adjusted.loc[changed, column] = clipped[changed]
            for team in changed:
                changes.append({
                    'stroke_team': team, 'parameter': column,
                    'group': group, 'original': values[team],
                    'adjusted': clipped[team], 'low_fence': low,
                    'high_fence': high})

    report = pd.DataFrame(changes, columns=[
        'stroke_team', 'parameter', 'group', 'original', 'adjusted',
        'low_fence', 'high_fence'])
    return adjusted, report
