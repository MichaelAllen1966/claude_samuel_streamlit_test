"""
Pathway simulation utilities for the SAMueL-3 app (LOCAL USE ONLY).

Copied from the SAMueL-3 analysis repository
(https://github.com/samuel-book/samuel-3/tree/main/8_clinical_pathway_simulation,
notebook 01_pathway_improvement.ipynb), so that the app's results are made with
exactly the same methods as the paper analysis. Keep the copies in step with
that repository if the methods change there.

These modules read patient-level data, so they are used only by
data_processing/make_pathway_results.py, never by the app itself. The app
reads only the aggregated results that script writes to streamlit_data/pathway/.

The original 'plotting' module (matplotlib figures for the notebook) is not
copied: the app draws its own interactive charts.

Modules
-------
data_selection : load SSNAP data and select the modelled population.
sim_parameters : summarise each stroke team's pathway for the simulation.
benchmark      : thrombolysis choice model and benchmark decisions.
pathway_model  : pathway simulation, scenarios and outcomes.
mt_model       : thrombectomy model for ischaemic stroke with NIHSS > 5.
geography      : expected transfer times from the geography tables.
outliers       : pull outlying team parameters in to the 1.5 x IQR fences
                 (added for the app).
"""

from .data_selection import load_and_select
from .sim_parameters import calculate_sim_parameters
from .benchmark import ThrombolysisBenchmark
from .pathway_model import PathwayModel, SCENARIOS
from .geography import load_expected_transfer_times
from .mt_model import (calculate_mt_parameters, ThrombectomyModel,
                       MT_SCENARIOS, select_target_group)
from .outliers import pull_in_outliers
