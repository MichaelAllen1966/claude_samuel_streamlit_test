"""
Thrombolysis choice model and benchmark decisions.

Follows the SAMueL-2 demo (`ThrombolysisChoiceOutcome.run_choice_model`):

1. Fit an XGBoost classifier predicting use of thrombolysis for patients
   arriving within 4 hours of known stroke onset, with stroke team as
   one-hot encoded features.
2. Estimate each team's effect on the log-odds of thrombolysis as the mean
   of the summed stroke team SHAP values across that team's own patients.
3. Label the teams with the highest effect as *benchmark* teams.
4. For each patient, predict the decision of every benchmark team; the
   benchmark decision is the majority vote.

SHAP values are calculated with XGBoost's built-in TreeSHAP
(`pred_contribs=True`), which gives the same values as `shap.TreeExplainer`
and is faster on large data.

Differences from SAMueL-2 (deliberate):
* The benchmark decision is a strict majority vote (yes if at least half of
  benchmark teams would thrombolyse). SAMueL-2 stored the proportion of
  benchmark teams voting yes.
* A cross-validated ROC AUC is available (`cross_validated_auc`) in
  addition to the in-sample AUC.
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

FEATURES = [
    'onset_to_arrival_time',
    'onset_during_sleep',
    'arrival_to_scan_time',
    'infarction',
    'stroke_severity',
    'precise_onset_known',
    'prior_disability',
    'afib_anticoagulant',
    'age',
]
TARGET = 'thrombolysis'
ARRIVAL_WINDOW_MINS = 240


class ThrombolysisBenchmark:
    """
    Thrombolysis choice model and benchmark decisions.

    Parameters
    ----------
    data : pd.DataFrame
        Selected records from `load_and_select`.
    n_benchmark_teams : int
        Number of benchmark teams (25 in SAMueL-2).
    random_state : int
        Random seed for model fitting and cross-validation.
    """

    def __init__(self, data, n_benchmark_teams=25, random_state=42):
        self.n_benchmark_teams = n_benchmark_teams
        self.random_state = random_state

        # Patients arriving within 4 hours of known onset
        mask = ((data['onset_known'] == 1) &
                (data['onset_to_arrival_time'] <= ARRIVAL_WINDOW_MINS))
        self.data = data.loc[mask, ['stroke_team'] + FEATURES + [TARGET]]
        self.data = self.data.reset_index(drop=True)
        self.stroke_teams = sorted(self.data['stroke_team'].unique())
        self.n_patients = len(self.data)

    def _make_X(self, data, team=None):
        """Features with one-hot stroke team (optionally set every row to
        `team`)."""
        teams = (pd.Series(team, index=data.index) if team is not None
                 else data['stroke_team'])
        one_hot = pd.get_dummies(
            pd.Categorical(teams, categories=self.stroke_teams),
            dtype=float)
        one_hot.index = data.index
        one_hot.columns = [f'team_{t}' for t in self.stroke_teams]
        return pd.concat([data[FEATURES].astype(float), one_hot], axis=1)

    def _new_model(self):
        # learning_rate=0.5 as in SAMueL-2 (keeps sparse team effects)
        return xgb.XGBClassifier(
            learning_rate=0.5, random_state=self.random_state, verbosity=0)

    def cross_validated_auc(self, n_splits=5):
        """
        Stratified k-fold ROC AUC (held-out folds), for guidance on model
        discrimination.

        Returns
        -------
        pd.Series of AUC per fold.
        """
        X = self._make_X(self.data)
        y = self.data[TARGET].values
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True,
                              random_state=self.random_state)
        aucs = []
        for train_idx, test_idx in skf.split(X, y):
            model = self._new_model()
            model.fit(X.iloc[train_idx], y[train_idx])
            proba = model.predict_proba(X.iloc[test_idx])[:, 1]
            aucs.append(roc_auc_score(y[test_idx], proba))
        return pd.Series(aucs, index=pd.RangeIndex(1, n_splits + 1,
                                                   name='fold'), name='auc')

    def fit(self):
        """
        Fit the choice model on all patients, identify benchmark teams and
        calculate benchmark decisions.

        Sets
        ----
        in_sample_auc : float (all data used to fit; guidance only)
        team_results : pd.DataFrame indexed by stroke_team with columns
            n_patients, observed_thrombolysis, predicted_thrombolysis,
            team_shap (mean log-odds effect of team), benchmark (bool),
            benchmark_thrombolysis (majority vote rate),
            benchmark_ratio (benchmark / observed).
        benchmark_teams : list of benchmark stroke teams.
        """
        X = self._make_X(self.data)
        y = self.data[TARGET].values
        self.model = self._new_model()
        self.model.fit(X, y)

        proba = self.model.predict_proba(X)[:, 1]
        self.in_sample_auc = roc_auc_score(y, proba)

        # TreeSHAP contributions (last column is the bias term)
        contribs = self.model.get_booster().predict(
            xgb.DMatrix(X), pred_contribs=True)
        team_cols = [i for i, c in enumerate(X.columns)
                     if c.startswith('team_')]
        team_shap = contribs[:, team_cols].sum(axis=1)

        results = pd.DataFrame({
            'stroke_team': self.data['stroke_team'],
            'observed_thrombolysis': y,
            'predicted_thrombolysis': (proba >= 0.5).astype(int),
            'team_shap': team_shap})
        team_results = results.groupby('stroke_team').agg(
            n_patients=('observed_thrombolysis', 'size'),
            observed_thrombolysis=('observed_thrombolysis', 'mean'),
            predicted_thrombolysis=('predicted_thrombolysis', 'mean'),
            team_shap=('team_shap', 'mean'))
        team_results = team_results.sort_values('team_shap', ascending=False)
        team_results['benchmark'] = False
        team_results.iloc[:self.n_benchmark_teams,
                          team_results.columns.get_loc('benchmark')] = True
        self.benchmark_teams = list(
            team_results.index[team_results['benchmark']])

        # Benchmark decisions: majority vote of benchmark teams
        votes = np.zeros(len(X))
        for team in self.benchmark_teams:
            votes += self.model.predict(self._make_X(self.data, team=team))
        self.data['benchmark_vote'] = votes / len(self.benchmark_teams)
        self.data['benchmark_decision'] = (
            self.data['benchmark_vote'] >= 0.5).astype(int)

        bench = self.data.groupby('stroke_team')['benchmark_decision'].mean()
        team_results['benchmark_thrombolysis'] = bench
        team_results['benchmark_ratio'] = (
            team_results['benchmark_thrombolysis'] /
            team_results['observed_thrombolysis'].replace(0, np.nan))
        self.team_results = team_results.sort_index()
        return self
