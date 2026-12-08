"""
Thrombectomy (MT) pathway model for ischaemic stroke with NIHSS > 5.

For each stroke team (the team the patient first arrived at), patients in
the target group (infarction and NIHSS > 5) are simulated as follows:

1. Onset time known: Bernoulli(p_known).
2. Arrival within the arrival window (default 6 hours) of known onset:
   Bernoulli(p_within_window). Only these *eligible* patients can be
   treated in the model; all parameters below are estimated from eligible
   patients only.
3. Thrombectomy (eligible only): Bernoulli(p_mt).
4. Thrombolysis (eligible only), given at the first (IVT) unit:
   Bernoulli(p_ivt_given_mt) for MT patients (the team's observed
   proportion, or the pooled one if the team has fewer than `min_n` MT
   patients; see `ivt_given_mt`), before thrombectomy, and the team's observed
   Bernoulli(p_ivt_given_no_mt) for others.
5. Times: onset-to-arrival (capped at the arrival window) and
   arrival-to-puncture for MT patients, and onset-to-needle for IVT
   patients, each sampled from log-normal distributions fitted to the
   team's own eligible patients (pooled values where a team has fewer than
   `min_n` patients).

Results are per 1,000 patients in the target group (all arrivals), so
treatment of patients with unknown onset or later arrival is not included.

Outcomes come from the stroke-outcome continuous model. Each patient
has an LVO status that is sampled once and is the same in every scenario,
so a scenario never changes a patient's stroke type. A team's LVO
proportion (eligible patients) is fixed at current practice: its
thrombectomy rate plus, for the rest, the pooled LVO proportion recorded
among thrombolysis-only patients. Only LVO patients can have thrombectomy
(probability p_mt / p_lvo), so extra thrombectomy in a scenario goes to
LVO patients. For patients receiving both, stroke-outcome uses whichever
treatment gives the better outcome. Outcome change is relative to no
treatment. The good outcome reported for this model is mRS 0-2 (mRS 0-1
is also kept).

Net delay (IVT-only teams)
--------------------------
net delay = median arrival-to-puncture at the team
            - median arrival-to-puncture at MT centres (pooled)
            - expected transfer time (road travel time from the team's unit
              to its thrombectomy transfer unit, from the geography tables)
(eligible patients only). Team values are used where the team has at least
`min_n` eligible MT patients; otherwise the pooled value for all IVT-only
teams (pooled median arrival-to-puncture minus MT-centre median minus the
median expected transfer time of those patients). For these teams the
arrival-to-puncture median is rebuilt as MT-centre median + pooled net
delay + the team's own expected transfer time.

Scenarios
---------
* onset: proportion with known onset raised to the upper quartile across
  teams (target group only), if currently lower.
* mt_rate: thrombectomy rate (eligible patients) raised to the upper
  quartile across thrombectomy centres, if currently lower.
* net_delay: net delay at IVT-only teams reduced to a target (default: the
  lower quartile across IVT-only teams with their own estimate), if
  currently higher. Transfer time is unchanged. Applied as a shift of the
  median arrival-to-puncture time.
"""

import contextlib
import io

import numpy as np
import pandas as pd
from stroke_outcome.continuous_outcome import Continuous_outcome
import stroke_outcome.outcome_utilities as outcome_utilities

MT_SCENARIOS = [
    'base',
    'onset',
    'mt_rate',
    'net_delay',
    'onset+mt_rate',
    'onset+net_delay',
    'mt_rate+net_delay',
    'onset+mt_rate+net_delay',
]

MT_METRICS = [
    'thrombectomy_pct',
    'thrombolysis_pct',
    'onset_to_puncture_mins',
    'additional_mrs_0_2_per_1000',
    'additional_mrs_0_1_per_1000',
    'mrs_reduction_per_1000',
    'utility_gain_per_1000',
]


def select_target_group(data, min_nihss=6):
    """Ischaemic stroke (infarction == 1) with NIHSS >= min_nihss
    (default NIHSS > 5)."""
    mask = (data['infarction'] == 1) & (data['stroke_severity'] >= min_nihss)
    return data[mask]


def _lognormal_fit(times):
    """Mean and SD of ln(times > 0), and number of values used."""
    times = times[times > 0].dropna()
    ln_t = np.log(times)
    return ln_t.mean(), ln_t.std(), len(times)


def calculate_mt_parameters(data, transfer_mins,
                            mt_centre_col='thrombectomy_centre',
                            min_n=10, min_nihss=6, arrival_window_mins=360):
    """
    Thrombectomy pathway parameters for the target group by stroke team.

    Parameters
    ----------
    data : pd.DataFrame
        Selected records (all patients); the target group is taken here.
    transfer_mins : pd.Series
        Expected transfer time (minutes) to the thrombectomy unit, indexed
        by stroke_team (from `load_expected_transfer_times`). Missing values
        for IVT-only teams are replaced by the median across IVT-only teams.
    mt_centre_col : str
        Column flagging that the (first) team is a thrombectomy centre.
        A team is an MT centre if at least half its records are flagged.
    min_n : int
        Minimum patients for a team-level time distribution, net delay or
        proportion of MT patients given IVT;
        below this, pooled values are used.
    min_nihss : int
        Lowest NIHSS included (6 = NIHSS > 5).
    arrival_window_mins : float
        Eligible patients arrive within this time of known onset.

    Returns
    -------
    params : pd.DataFrame indexed by stroke_team.
    pooled : dict of national/pooled values (benchmark MT rate, net delay
        components, LVO proportion, pooled time distributions).
    """
    group = select_target_group(data, min_nihss)
    known = group['onset_known'] == 1
    window = (group['onset_to_arrival_time'] >= 0) & (
        group['onset_to_arrival_time'] <= arrival_window_mins)
    eligible = known & window
    mt = group['thrombectomy'] == 1
    ivt = group['thrombolysis'] == 1

    team_is_mtc = data.groupby('stroke_team')[mt_centre_col].mean() >= 0.5
    mtc = group['stroke_team'].map(team_is_mtc).fillna(False).astype(bool)
    e_mt = eligible & mt

    # Expected transfer time by team (IVT-only teams; missing -> median)
    ivt_only_teams = team_is_mtc.index[~team_is_mtc]
    transfer = transfer_mins.reindex(team_is_mtc.index).astype(float)
    transfer_fill = transfer.reindex(ivt_only_teams).median()
    transfer_from_geog = transfer.notna()
    transfer = transfer.fillna(transfer_fill)
    transfer[team_is_mtc] = 0.0

    # Pooled values (eligible patients only)
    pooled = {'arrival_window_mins': arrival_window_mins}
    pooled['mt_rate_mt_centres'] = group.loc[mtc & eligible,
                                             'thrombectomy'].mean()
    pooled['median_atp_mt_centres'] = (
        group.loc[mtc & e_mt, 'arrival_to_thrombectomy_time'].median())
    ivt_only_mt = ~mtc & e_mt & group['arrival_to_thrombectomy_time'].notna()
    pooled['median_atp_ivt_only'] = (
        group.loc[ivt_only_mt, 'arrival_to_thrombectomy_time'].median())
    pooled['median_transfer_ivt_only'] = (
        group.loc[ivt_only_mt, 'stroke_team'].map(transfer).median())
    pooled['transfer_fill_mins'] = transfer_fill
    pooled['net_delay_ivt_only'] = (
        pooled['median_atp_ivt_only'] - pooled['median_atp_mt_centres'] -
        pooled['median_transfer_ivt_only'])
    # Observed thrombolysis (at the first unit, before thrombectomy) among
    # eligible MT patients. Used for teams with fewer than min_n MT patients,
    # whose own proportion would be too unstable (often 0 or 1).
    pooled['p_ivt_given_mt'] = ivt[e_mt].mean()
    ivt_not_mt = group[eligible & ivt & ~mt]
    pooled['p_lvo_ivt_only'] = (
        (ivt_not_mt['lvo'] == 1).sum() / ivt_not_mt['lvo'].notna().sum())
    pooled['ota_mt'] = _lognormal_fit(
        group.loc[e_mt, 'onset_to_arrival_time'])
    pooled['otn'] = _lognormal_fit(
        group.loc[eligible & ivt, 'onset_to_thrombolysis_time'])
    pooled['atp_mtc'] = _lognormal_fit(
        group.loc[mtc & e_mt, 'arrival_to_thrombectomy_time'])
    pooled['atp_ivt_only'] = _lognormal_fit(
        group.loc[~mtc & e_mt, 'arrival_to_thrombectomy_time'])

    rows = []
    for team, df in group.groupby('stroke_team'):
        k = df['onset_known'] == 1
        e = eligible[df.index]
        m = df['thrombectomy'] == 1
        i = df['thrombolysis'] == 1
        is_mtc = bool(team_is_mtc.get(team, False))
        row = {'stroke_team': team,
               'mt_centre': is_mtc,
               'group_n': len(df),
               'eligible_n': int(e.sum()),
               'p_known': k.mean(),
               'p_within_window': e[k].mean() if k.any() else 0.0,
               'p_mt': m[e].mean() if e.any() else 0.0,
               'p_ivt': i[e].mean() if e.any() else 0.0,
               'p_ivt_given_mt': (i[e & m].mean() if (e & m).sum() >= min_n
                                  else pooled['p_ivt_given_mt']),
               'ivt_given_mt_from_team': bool((e & m).sum() >= min_n),
               'p_ivt_given_no_mt': (i[e & ~m].mean()
                                     if (e & ~m).any() else 0.0),
               'mt_n': int((e & m).sum())}

        # Time distributions (team if enough patients, else pooled)
        fits = {
            'ota': (_lognormal_fit(df.loc[e & m, 'onset_to_arrival_time']),
                    pooled['ota_mt']),
            'otn': (_lognormal_fit(
                df.loc[e & i, 'onset_to_thrombolysis_time']), pooled['otn']),
            'atp': (_lognormal_fit(
                df.loc[e & m, 'arrival_to_thrombectomy_time']),
                pooled['atp_mtc'] if is_mtc else pooled['atp_ivt_only'])}
        for name, (team_fit, pooled_fit) in fits.items():
            use_team = team_fit[2] >= min_n and team_fit[1] > 0
            mu, sigma, _ = team_fit if use_team else pooled_fit
            row[f'{name}_mu'] = mu
            row[f'{name}_sigma'] = sigma
            row[f'{name}_from_team'] = use_team

        # Net delay (IVT-only teams)
        row['expected_transfer_mins'] = transfer[team]
        row['transfer_from_geography'] = bool(transfer_from_geog[team])
        if is_mtc:
            row['net_delay'] = 0.0
            row['net_delay_from_team'] = False
        else:
            atp = df.loc[e & m, 'arrival_to_thrombectomy_time'].dropna()
            if len(atp) >= min_n:
                row['net_delay'] = (atp.median() -
                                    pooled['median_atp_mt_centres'] -
                                    transfer[team])
                row['net_delay_from_team'] = True
            else:
                row['net_delay'] = pooled['net_delay_ivt_only']
                row['net_delay_from_team'] = False
                # Rebuild arrival-to-puncture median from its components
                if not row['atp_from_team']:
                    median_atp = (pooled['median_atp_mt_centres'] +
                                  row['net_delay'] + transfer[team])
                    row['atp_mu'] = np.log(max(median_atp, 1))
        rows.append(row)

    params = pd.DataFrame(rows).set_index('stroke_team').sort_index()
    return params, pooled


class ThrombectomyModel:
    """
    Simulate the target group (ischaemic, NIHSS > 5) for each team and
    scenario.

    Parameters
    ----------
    params, pooled : outputs of `calculate_mt_parameters`.
    trials : int
        Replications per team and scenario.
    seed : int
        Base random seed (common random numbers across scenarios).
    onset_known_quantile : float
        Quantile of teams' p_known used as the onset target.
    mt_rate_quantile : float
        Quantile of thrombectomy centres' p_mt used as the thrombectomy rate
        target (centres show what is achievable with thrombectomy on site).
    net_delay_target : float or None
        Target net delay (minutes) for IVT-only teams. None uses the lower
        quartile of team-level net delays.
    ivt_given_mt : float or None
        Proportion of MT patients also receiving IVT (at the first unit,
        before thrombectomy), applied to all teams. None (default) uses each
        team's observed proportion (pooled where the team has fewer than
        `min_n` MT patients; see `calculate_mt_parameters`).
    cap_net_delay : bool
        Cap IVT-only teams' net delay at the Tukey fences (Q1 - k*IQR,
        Q3 + k*IQR, k = `iqr_multiplier`) of team-level estimates, shifting
        the team's median arrival-to-puncture by the same amount. Applies to
        all scenarios.
    iqr_multiplier : float
        k for the fences.
    """

    def __init__(self, params, pooled, trials=30, seed=42,
                 onset_known_quantile=0.75, mt_rate_quantile=0.75,
                 net_delay_target=None,
                 ivt_given_mt=None, cap_net_delay=True, iqr_multiplier=1.5):
        self.params = params.copy()
        self.pooled = pooled
        self.trials = trials
        self.seed = seed
        self.onset_target = params['p_known'].quantile(onset_known_quantile)
        # Thrombectomy rate target: upper quartile of MT centres' own rates
        # (rather than their pooled rate), mirroring the onset target, so the
        # target is a rate that a quarter of centres already achieve.
        self.mt_rate_target = params.loc[params['mt_centre'], 'p_mt'].quantile(
            mt_rate_quantile)

        # Cap outlying net delays (IVT-only teams)
        self.net_delay_fences = None
        self.n_net_delay_capped = 0
        if cap_net_delay:
            ivt_only = ~self.params['mt_centre']
            own = self.params.loc[ivt_only & self.params['net_delay_from_team'],
                                  'net_delay']
            q1, q3 = own.quantile(0.25), own.quantile(0.75)
            low = q1 - iqr_multiplier * (q3 - q1)
            high = q3 + iqr_multiplier * (q3 - q1)
            self.net_delay_fences = (low, high)
            old = self.params['net_delay']
            new = old.where(~ivt_only, old.clip(low, high))
            shift = new - old
            median_atp = np.maximum(np.exp(self.params['atp_mu']) + shift, 1)
            self.params['atp_mu'] = np.log(median_atp)
            self.params['net_delay'] = new
            self.n_net_delay_capped = int((shift != 0).sum())

        if net_delay_target is None:
            own = self.params[~self.params['mt_centre'] &
                              self.params['net_delay_from_team']]
            net_delay_target = own['net_delay'].quantile(0.25)
        self.net_delay_target = net_delay_target

        if ivt_given_mt is not None:
            self.params['p_ivt_given_mt'] = ivt_given_mt
        self.ivt_given_mt = ivt_given_mt

        sigma_cols = [c for c in self.params if c.endswith('_sigma')]
        self.params[sigma_cols] = self.params[sigma_cols].fillna(0)

        # Proportion of eligible patients with LVO, fixed at current
        # practice: the thrombectomy rate plus, for other eligible patients,
        # the pooled LVO proportion recorded among thrombolysis-only
        # patients. Scenarios that raise the thrombectomy rate treat more
        # of these LVO patients (p_mt / p_lvo is capped at 1).
        self.params['p_lvo'] = (
            self.params['p_mt'] +
            (1 - self.params['p_mt']) * pooled['p_lvo_ivt_only'])

        # Untreated cumulative mRS probabilities (columns mRS<=0 ... mRS<=6)
        mrs_dists = outcome_utilities.import_mrs_dists_from_file()
        self.p_cum_untreated = {
            1: mrs_dists.loc['no_treatment_nlvo'].values.astype(float),
            2: mrs_dists.loc['no_treatment_lvo'].values.astype(float)}

    def scenario_params(self, scenario):
        """Team parameters adjusted for a scenario such as 'onset+mt_rate'."""
        p = self.params.copy()
        changes = [] if scenario == 'base' else scenario.split('+')
        for change in changes:
            if change == 'onset':
                p['p_known'] = np.maximum(p['p_known'], self.onset_target)
            elif change == 'mt_rate':
                p['p_mt'] = np.maximum(
                    p['p_mt'], self.mt_rate_target)
            elif change == 'net_delay':
                reduction = np.where(
                    ~p['mt_centre'],
                    np.maximum(p['net_delay'] - self.net_delay_target, 0), 0)
                median_atp = np.maximum(np.exp(p['atp_mu']) - reduction, 1)
                p['atp_mu'] = np.log(median_atp)
                p['net_delay'] = p['net_delay'] - reduction
            else:
                raise ValueError(f'Unknown scenario change: {change}')
        return p

    def _sample_team(self, row, rng):
        """Sample treatments and times for `trials` replications of one
        team's target group. Returns a dict of (trials, n) arrays."""
        n = int(row['group_n'])
        shape = (self.trials, n)
        known = rng.random(shape) < row['p_known']
        in_window = rng.random(shape) < row['p_within_window']
        eligible = known & in_window
        # LVO status is a property of the patient, sampled once and the same
        # in every scenario (common random numbers). Only LVO patients can
        # have thrombectomy, so extra thrombectomy in a scenario goes to LVO
        # patients and never changes a patient's stroke type.
        u_mt = rng.random(shape)
        u_ivt = rng.random(shape)
        ota = np.minimum(
            rng.lognormal(row['ota_mu'], row['ota_sigma'], shape),
            self.pooled['arrival_window_mins'])
        atp = rng.lognormal(row['atp_mu'], row['atp_sigma'], shape)
        otn = rng.lognormal(row['otn_mu'], row['otn_sigma'], shape)
        otp = ota + atp
        lvo = rng.random(shape) < row['p_lvo']
        p_mt_given_lvo = (min(row['p_mt'] / row['p_lvo'], 1.0)
                          if row['p_lvo'] > 0 else 0.0)
        mt = eligible & lvo & (u_mt < p_mt_given_lvo)
        ivt = eligible & np.where(mt, u_ivt < row['p_ivt_given_mt'],
                                  u_ivt < row['p_ivt_given_no_mt'])
        return dict(n=n, mt=mt, ivt=ivt, otn=otn, otp=otp, lvo=lvo)

    def simulate_team(self, row, rng):
        """Simulate `trials` replications of one team's target group."""
        s = self._sample_team(row, rng)
        n, mt, ivt, otn, otp = s['n'], s['mt'], s['ivt'], s['otn'], s['otp']
        lvo = s['lvo']

        results = pd.DataFrame(index=pd.RangeIndex(self.trials, name='trial'))
        results['thrombectomy_pct'] = mt.mean(axis=1) * 100
        results['thrombolysis_pct'] = ivt.mean(axis=1) * 100
        with np.errstate(invalid='ignore'):
            results['onset_to_puncture_mins'] = (
                np.where(mt, otp, 0).sum(axis=1) / mt.sum(axis=1))

        treated = mt | ivt
        trial_idx = np.nonzero(treated)[0]
        if len(trial_idx) == 0:
            for m in MT_METRICS[3:]:
                results[m] = 0.0
            return results
        mt_t = mt[treated]
        ivt_t = ivt[treated]
        stroke_type = np.where(lvo[treated], 2, 1)
        outcome = self.calculate_outcomes(
            stroke_type, ivt_t, np.where(ivt_t, otn[treated], 0.0),
            mt_t, np.where(mt_t, otp[treated], 0.0))
        per_trial = outcome.groupby(trial_idx).sum().reindex(
            results.index, fill_value=0)
        scale = 1000 / n
        results['additional_mrs_0_2_per_1000'] = (
            per_trial['mrs_0_2_gain'] * scale)
        results['additional_mrs_0_1_per_1000'] = (
            per_trial['mrs_0_1_gain'] * scale)
        results['mrs_reduction_per_1000'] = -per_trial['mrs_shift'] * scale
        results['utility_gain_per_1000'] = (
            per_trial['utility_shift'] * scale)
        return results

    def calculate_outcomes(self, stroke_type, ivt, otn, mt, otp):
        """Outcome change from treatment for treated patients (IVT and/or
        MT). Returns mrs_0_1_gain, mrs_0_2_gain (change in probability of
        mRS 0-1 and 0-2), mrs_shift and utility_shift per patient.
        """
        patients = pd.DataFrame({
            'stroke_type_code': stroke_type.astype(int),
            'onset_to_needle_mins': otn.astype(float),
            'ivt_chosen_bool': ivt.astype(int),
            'onset_to_puncture_mins': otp.astype(float),
            'mt_chosen_bool': mt.astype(int)})
        # Silence spurious 'might be improperly labelled' message
        with contextlib.redirect_stdout(io.StringIO()):
            model = Continuous_outcome()
        model.assign_patients_to_trial(patients)
        _, _, full = model.calculate_outcomes()
        p_untreated = np.where((stroke_type == 2)[:, None],
                               self.p_cum_untreated[2],
                               self.p_cum_untreated[1])
        gain = full['each_patient_mrs_dist_post_stroke'] - p_untreated
        return pd.DataFrame({
            'mrs_0_1_gain': gain[:, 1],
            'mrs_0_2_gain': gain[:, 2],
            'mrs_shift': full['each_patient_mrs_shift'],
            'utility_shift': full['each_patient_utility_shift']})

    def simulated_onset_to_puncture(self, scenario='base'):
        """
        Simulated onset-to-puncture times (minutes) for all thrombectomy
        patients in all trials and teams, for checking against observed
        times. Uses the same random numbers as `run`.
        """
        p = self.scenario_params(scenario)
        times = []
        for team_number, (team, row) in enumerate(p.iterrows()):
            rng = np.random.default_rng([self.seed, team_number])
            s = self._sample_team(row, rng)
            times.append(s['otp'][s['mt']])
        return np.concatenate(times)

    def run(self, scenarios=MT_SCENARIOS):
        """
        Run each scenario for each team.

        Sets trial_results, team_results (mean and 95% interval across
        trials) and summary (all teams combined, weighted by target group
        size).
        """
        all_trials = []
        for scenario in scenarios:
            p = self.scenario_params(scenario)
            for team_number, (team, row) in enumerate(p.iterrows()):
                rng = np.random.default_rng([self.seed, team_number])
                res = self.simulate_team(row, rng)
                res['stroke_team'] = team
                res['scenario'] = scenario
                res['group_n'] = row['group_n']
                all_trials.append(res.reset_index())
        self.trial_results = pd.concat(all_trials, ignore_index=True)
        self.scenarios = list(scenarios)

        grouped = self.trial_results.groupby(['scenario', 'stroke_team'])
        self.team_results = _mean_and_interval(grouped, MT_METRICS)
        self.team_results = self.team_results.reindex(
            pd.MultiIndex.from_product([self.scenarios, self.params.index],
                                       names=['scenario', 'stroke_team']))

        # All teams combined for each trial (weighted by group size;
        # onset-to-puncture weighted by number of MT patients)
        df = self.trial_results.copy()
        weighted = [m for m in MT_METRICS if m != 'onset_to_puncture_mins']
        for m in weighted:
            df[m] = df[m] * df['group_n']
        df['n_mt'] = self.trial_results['thrombectomy_pct'] / 100 * df['group_n']
        df['otp_x_mt'] = (
            self.trial_results['onset_to_puncture_mins'].fillna(0) *
            df['n_mt'])
        national = df.groupby(['scenario', 'trial']).sum(numeric_only=True)
        for m in weighted:
            national[m] = national[m] / national['group_n']
        national['onset_to_puncture_mins'] = (
            national['otp_x_mt'] / national['n_mt'])
        self.summary = _mean_and_interval(
            national.groupby('scenario'), MT_METRICS).reindex(self.scenarios)
        return self


def _mean_and_interval(grouped, metrics):
    """Mean, 2.5th and 97.5th percentiles across trials."""
    out = pd.concat({
        'mean': grouped[metrics].mean(),
        'low_95': grouped[metrics].quantile(0.025),
        'high_95': grouped[metrics].quantile(0.975)}, axis=1)
    out.columns = [f'{m}_{stat}' for stat, m in out.columns]
    return out
