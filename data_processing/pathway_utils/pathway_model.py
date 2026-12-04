"""
Stroke pathway simulation (thrombolysis only) with outcomes from the
`stroke-outcome` continuous outcome model.

Pathway logic follows `Pathway.model_ssnap_pathway_scenarios` in the
SAMueL-2 demo. Outcomes differ: SAMueL-2 used a single odds-ratio formula
for the probability of mRS 0-1; here each thrombolysed patient's full mRS
distribution is calculated with `stroke_outcome.Continuous_outcome`
(separately for nLVO and LVO), giving:

* additional patients with mRS 0-1 (per 1,000 admissions)
* reduction in total mRS points (per 1,000 admissions)
* gain in utility (per 1,000 admissions)

All outcome changes are relative to the same patients not receiving
thrombolysis. Thrombectomy is not modelled: LVO patients receive the
LVO + IVT effect only.

Randomness
----------
Each stroke team uses its own seeded random number generator, re-created
identically for every scenario (common random numbers). Differences between
scenarios are therefore not driven by different random draws. Intervals are
the 2.5th and 97.5th percentiles across trials: they reflect simulation
(sampling) variation only, not uncertainty in the input parameters.
"""

import contextlib
import io

import numpy as np
import pandas as pd
from stroke_outcome.continuous_outcome import Continuous_outcome
import stroke_outcome.outcome_utilities as outcome_utilities

# Order of scenarios for tables and figures
SCENARIOS = [
    'base',
    'speed',
    'onset',
    'benchmark',
    'ambo',
    'speed+onset',
    'speed+benchmark',
    'onset+benchmark',
    'speed+onset+benchmark',
    'speed+onset+benchmark+ambo',
]

METRICS = [
    'thrombolysis_pct',
    'onset_to_needle_mins',
    'additional_mrs_0_1_per_1000',
    'mrs_reduction_per_1000',
    'utility_gain_per_1000',
]


class PathwayModel:
    """
    Pathway simulation for each stroke team and scenario.

    Parameters
    ----------
    params : pd.DataFrame
        Output of `calculate_sim_parameters` (indexed by stroke_team).
    benchmark_ratio : pd.Series or None
        Benchmark / observed thrombolysis ratio by stroke team (from
        `ThrombolysisBenchmark.team_results['benchmark_ratio']`). Needed for
        benchmark scenarios.
    trials : int
        Number of replications per team and scenario.
    seed : int
        Base random seed.
    lvo_source : {'pooled', 'team'}
        Proportion of thrombolysed patients with LVO: national pooled value,
        or each team's own value (falls back to pooled where a team has
        fewer than `min_lvo_known` thrombolysed patients with LVO recorded).
    min_lvo_known : int
        See `lvo_source`.
    allowed_onset_to_needle : float
        Latest onset-to-needle time allowed (minutes).
    allowed_overrun : float
        Allowed overrun for slow scan-to-needle (minutes). Patients need at
        least this time left after the scan to proceed, and onset-to-needle
        is capped at allowed_onset_to_needle + allowed_overrun.
    speed_target_mins : float
        Arrival-to-scan and scan-to-needle times in the speed scenario.
    speed_scan_within_4hrs : float
        Proportion scanned within 4 hours of arrival in the speed scenario.
    onset_known_quantile : float
        Quantile of teams' onset_known used as the target in the onset
        scenario.
    ambo_saving_mins : float
        Reduction in median onset-to-arrival time in the ambo scenario.
    """

    def __init__(self, params, benchmark_ratio=None, trials=30, seed=42,
                 lvo_source='pooled', min_lvo_known=30,
                 allowed_onset_to_needle=270, allowed_overrun=15,
                 speed_target_mins=15, speed_scan_within_4hrs=0.95,
                 onset_known_quantile=0.75, ambo_saving_mins=15):
        self.params = params.copy()
        self.benchmark_ratio = benchmark_ratio
        self.trials = trials
        self.seed = seed
        self.allowed_onset_to_needle = allowed_onset_to_needle
        self.allowed_overrun = allowed_overrun
        self.speed_target_mins = speed_target_mins
        self.speed_scan_within_4hrs = speed_scan_within_4hrs
        self.onset_known_quantile = onset_known_quantile
        self.ambo_saving_mins = ambo_saving_mins

        # Proportion of thrombolysed patients with LVO
        self.pooled_prop_lvo = (self.params['lvo_n'].sum() /
                                self.params['lvo_known_n'].sum())
        if lvo_source == 'team':
            use_team = self.params['lvo_known_n'] >= min_lvo_known
            self.params['p_lvo'] = np.where(
                use_team, self.params['prop_lvo_thrombolysed'],
                self.pooled_prop_lvo)
        elif lvo_source == 'pooled':
            self.params['p_lvo'] = self.pooled_prop_lvo
        else:
            raise ValueError("lvo_source must be 'pooled' or 'team'")

        # Log-normal SDs are NaN where a team has fewer than two times
        # (no thrombolysed patients); use 0 so arrays stay finite.
        sigma_cols = [c for c in self.params if c.endswith('_sigma')]
        self.params[sigma_cols] = self.params[sigma_cols].fillna(0)

        # Untreated probability of mRS 0-1 for nLVO and LVO
        mrs_dists = outcome_utilities.import_mrs_dists_from_file()
        self.p_mrs01_untreated = {
            1: mrs_dists.loc['no_treatment_nlvo', 'mRS<=1'],
            2: mrs_dists.loc['no_treatment_lvo', 'mRS<=1']}

    # ------------------------------------------------------------------
    # Scenarios
    # ------------------------------------------------------------------
    def scenario_params(self, scenario):
        """Return team parameters adjusted for a scenario name such as
        'speed+onset'."""
        p = self.params.copy()
        changes = [] if scenario == 'base' else scenario.split('+')
        for change in changes:
            if change == 'speed':
                p['scan_within_4_hrs'] = self.speed_scan_within_4hrs
                p['arrival_scan_arrival_mins_mu'] = np.log(
                    self.speed_target_mins)
                p['arrival_scan_arrival_mins_sigma'] = 0
                p['scan_needle_mins_mu'] = np.log(self.speed_target_mins)
                p['scan_needle_mins_sigma'] = 0
            elif change == 'onset':
                target = self.params['onset_known'].quantile(
                    self.onset_known_quantile)
                p['onset_known'] = np.maximum(p['onset_known'], target)
            elif change == 'benchmark':
                if self.benchmark_ratio is None:
                    raise ValueError('benchmark_ratio needed for benchmark')
                ratio = self.benchmark_ratio.reindex(p.index).fillna(1)
                p['eligible'] = np.clip(p['eligible'] * ratio, 0, 1)
            elif change == 'ambo':
                median = np.exp(p['onset_arrival_mins_mu'])
                median = np.maximum(median - self.ambo_saving_mins, 1)
                p['onset_arrival_mins_mu'] = np.log(median)
            else:
                raise ValueError(f'Unknown scenario change: {change}')
        return p

    # ------------------------------------------------------------------
    # Simulation of one team
    # ------------------------------------------------------------------
    def simulate_team(self, row, rng):
        """
        Simulate `trials` replications of one team's admissions.

        Returns
        -------
        pd.DataFrame with one row per trial and columns METRICS.
        """
        n = int(row['admissions'])
        shape = (self.trials, n)

        onset_known = rng.random(shape) < row['onset_known']
        arrive_4hrs = rng.random(shape) < row['known_arrival_within_4hrs']
        onset_to_arrival = rng.lognormal(
            row['onset_arrival_mins_mu'], row['onset_arrival_mins_sigma'],
            shape)
        scan_4hrs = rng.random(shape) < row['scan_within_4_hrs']
        arrival_to_scan = rng.lognormal(
            row['arrival_scan_arrival_mins_mu'],
            row['arrival_scan_arrival_mins_sigma'], shape)
        time_left = self.allowed_onset_to_needle - (
            onset_to_arrival + arrival_to_scan)
        scanned_in_time = (onset_known & arrive_4hrs & scan_4hrs &
                           (time_left >= self.allowed_overrun))
        chosen = rng.random(shape) < row['eligible']
        treated = scanned_in_time & chosen
        scan_to_needle = rng.lognormal(
            row['scan_needle_mins_mu'], row['scan_needle_mins_sigma'], shape)
        onset_to_needle = np.clip(
            onset_to_arrival + arrival_to_scan + scan_to_needle, 0,
            self.allowed_onset_to_needle + self.allowed_overrun)
        is_lvo = rng.random(shape) < row['p_lvo']

        results = pd.DataFrame(index=pd.RangeIndex(self.trials, name='trial'))
        results['thrombolysis_pct'] = treated.mean(axis=1) * 100
        with np.errstate(invalid='ignore'):
            results['onset_to_needle_mins'] = (
                np.where(treated, onset_to_needle, 0).sum(axis=1) /
                treated.sum(axis=1))

        # Outcomes for thrombolysed patients (all trials in one call)
        trial_idx = np.nonzero(treated)[0]
        if len(trial_idx) == 0:
            for m in METRICS[2:]:
                results[m] = 0.0
            return results
        stroke_type = np.where(is_lvo[treated], 2, 1)
        outcome = self.calculate_outcomes(stroke_type,
                                          onset_to_needle[treated])
        per_trial = outcome.groupby(trial_idx).sum().reindex(
            results.index, fill_value=0)
        scale = 1000 / n
        results['additional_mrs_0_1_per_1000'] = (
            per_trial['mrs_0_1_gain'] * scale)
        results['mrs_reduction_per_1000'] = -per_trial['mrs_shift'] * scale
        results['utility_gain_per_1000'] = (
            per_trial['utility_shift'] * scale)
        return results

    def calculate_outcomes(self, stroke_type, onset_to_needle):
        """
        Outcome change from thrombolysis for treated patients.

        Parameters
        ----------
        stroke_type : array of int (1 = nLVO, 2 = LVO)
        onset_to_needle : array of float (minutes)

        Returns
        -------
        pd.DataFrame with columns mrs_0_1_gain (change in probability of
        mRS 0-1), mrs_shift (change in mean mRS; negative = better) and
        utility_shift (change in utility), one row per patient.
        """
        n = len(stroke_type)
        patients = pd.DataFrame({
            'stroke_type_code': stroke_type.astype(int),
            'onset_to_needle_mins': onset_to_needle.astype(float),
            'ivt_chosen_bool': np.ones(n, dtype=int),
            'onset_to_puncture_mins': np.zeros(n, dtype=float),
            'mt_chosen_bool': np.zeros(n, dtype=int)})
        # stroke-outcome prints a spurious 'might be improperly labelled'
        # message on each call (index dtype check fails under pandas 3);
        # silence printed output from model creation only.
        with contextlib.redirect_stdout(io.StringIO()):
            model = Continuous_outcome()
        model.assign_patients_to_trial(patients)
        _, _, full = model.calculate_outcomes()
        p_untreated = np.where(stroke_type == 2, self.p_mrs01_untreated[2],
                               self.p_mrs01_untreated[1])
        return pd.DataFrame({
            'mrs_0_1_gain': (full['each_patient_mrs_dist_post_stroke'][:, 1]
                             - p_untreated),
            'mrs_shift': full['each_patient_mrs_shift'],
            'utility_shift': full['each_patient_utility_shift']})

    # ------------------------------------------------------------------
    # Run all scenarios
    # ------------------------------------------------------------------
    def run(self, scenarios=SCENARIOS):
        """
        Run each scenario for each stroke team.

        Sets
        ----
        trial_results : long table (scenario, stroke_team, trial, METRICS)
        team_results : mean and 95% interval across trials, by scenario and
            stroke team
        summary : all teams combined (weighted by admissions), mean and 95%
            interval across trials, by scenario
        """
        all_trials = []
        for scenario in scenarios:
            p = self.scenario_params(scenario)
            for team_number, (team, row) in enumerate(p.iterrows()):
                rng = np.random.default_rng([self.seed, team_number])
                res = self.simulate_team(row, rng)
                res['stroke_team'] = team
                res['scenario'] = scenario
                res['admissions'] = row['admissions']
                all_trials.append(res.reset_index())
        self.trial_results = pd.concat(all_trials, ignore_index=True)
        self.scenarios = list(scenarios)

        # By team: mean and 95% interval across trials
        grouped = self.trial_results.groupby(['scenario', 'stroke_team'])
        self.team_results = pd.concat({
            'mean': grouped[METRICS].mean(),
            'low_95': grouped[METRICS].quantile(0.025),
            'high_95': grouped[METRICS].quantile(0.975)}, axis=1)
        self.team_results.columns = [
            f'{m}_{stat}' for stat, m in self.team_results.columns]
        self.team_results = self.team_results.reindex(
            pd.MultiIndex.from_product([self.scenarios, self.params.index],
                                       names=['scenario', 'stroke_team']))

        # All teams combined, weighted by admissions, for each trial
        df = self.trial_results.copy()
        weighted = [m for m in METRICS if m != 'onset_to_needle_mins']
        for m in weighted:
            df[m] = df[m] * df['admissions']
        # Onset-to-needle weighted by number thrombolysed
        df['n_treated'] = (self.trial_results['thrombolysis_pct'] / 100 *
                           df['admissions'])
        df['otn_x_treated'] = (
            self.trial_results['onset_to_needle_mins'].fillna(0) *
            df['n_treated'])
        national = df.groupby(['scenario', 'trial']).sum(numeric_only=True)
        for m in weighted:
            national[m] = national[m] / national['admissions']
        national['onset_to_needle_mins'] = (
            national['otn_x_treated'] / national['n_treated'])
        grouped = national.groupby('scenario')
        self.summary = pd.concat({
            'mean': grouped[METRICS].mean(),
            'low_95': grouped[METRICS].quantile(0.025),
            'high_95': grouped[METRICS].quantile(0.975)}, axis=1)
        self.summary.columns = [
            f'{m}_{stat}' for stat, m in self.summary.columns]
        self.summary = self.summary.reindex(self.scenarios)
        return self
