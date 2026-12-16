# SAMueL-3 StreamLit

## Background

You will build a streamlit web app, based on the latest documentation: https://docs.streamlit.io/

This document will be updated to include information on the project as you build the app.

This will be a new StreamLit web app loosed basely on the following:

Live app: https://stroke-predictions.streamlit.app/Thrombolysis_decisions
SAMueL-2 app code (GitHub): https://github.com/samuel-book/streamlit_combo_stroke. Use this as the reference for page design and methods (e.g. the Thrombolysis decisions page, its patient prototypes and benchmark teams).

With SAMueL-3 StreamLit I want to combine everything in a single repo.

## Data confidentiality

The Data directory will only be available locally - for processing raw data to summary tables that the StreamLit app can have access to (and can be public on GitHub). No individual patient data must ever be available on GitHub or in the StreamLit app. The streamlit app, when running cannot use this directory.

You may use, and publish the streamlit_data directory. This will be aggregated data analysis, or background models, that the App may use directly. Always check, before saving to this folder, that no individual patient data is transferred to the streamlit_data directory.

## Updating Git and GitHub

You may add, commit, push and merge changes to Git and GitHub. Always check no individual patient data is added to Git or GitHub.

Never force-add files that .gitignore blocks (for example with `git add -f`). If a needed file is blocked, list it and ask the user to force-add it themselves. 

## Code comments

All Python code must be commented. Comments explain *why* the code does what it does (the reasoning, assumptions and decisions behind it), not just *what* each line does. For example, explain why a value is suppressed, why a denominator excludes missing values, or why a statistical method was chosen, rather than restating the code. Every module and function should also have a docstring saying what it is for. Keep comments up to date when the code changes.

## Main pages

There will be five main pages:

1. Descriptive stats for all teams
2. Comparison of thrombolysis decisions between teams
3. Pathway improvements
4. Health Economics
5. Outcome after thrombolysis and/or thrombectomy (to be planned)

## Environment

The environment file is env.yml. This will need to be updated as new packages are added. When installign a new pacvkage, update the list and add version numbers to all packages.

## App structure

Multipage app using `st.navigation` / `st.Page` (Streamlit 1.67).

```
app.py                           # Entry point: page config and navigation
app_pages/
    descriptive_stats.py         # 1. Descriptive stats for all teams
    thrombolysis_decisions.py    # 2. Comparison of thrombolysis decisions between teams
    pathway_improvements.py      # 3. Pathway improvements (thrombolysis and thrombectomy simulation)
    health_economics.py          # 4. Health Economics
```

Pages are in `app_pages/` (not `pages/`) to avoid Streamlit's older automatic page discovery.

`app_pages/plain_english_summary.py` (sidebar: second, under Home; linked from the home page) explains the project and each page in plain English: the question each page answers, how, and the main caution. The per-page text lives in `app_utils/plain_english.py` and is also shown as a **Plain English summary** box at the top of each page (single source, so the two never disagree); model years and patient numbers are read from the info files in `streamlit_data/`. Update it when a page is added or changes purpose.

Run locally: `conda activate sam3-streamlit` then `streamlit run app.py`.

Status: Health economics is still a placeholder (not in the navigation); the other pages are live.

## Data processing (local only)

Scripts in `data_processing/` read patient-level data from `data/` and write aggregated tables to `streamlit_data/`. They are run locally by hand; the app never imports or runs them.

- `make_descriptive_stats.py` reads `data/cleaned_data.csv` and `data/stroke_teams_2025.csv`, and writes:
  - `streamlit_data/descriptive_stats.csv`: one row per subset (`all` / `arrive_4hrs`) x year (each year plus "2020 to 2025") x group ("All England & Wales", "All England", "All Wales", each stroke team). Covers patient mix, onset/arrival, ambulance and scan times, thrombolysis, thrombectomy (use, timings, transfers) and discharge outcomes. Modelled on https://stroke-predictions.streamlit.app/Descriptive_statistics. No regional groupings (dropped by request).
  - `streamlit_data/stroke_team_locations.csv`: team name, city, country, latitude/longitude, thrombectomy centre flag (`Use_MT`, 2025) and thrombectomy unit.
- Disclosure control: any statistic based on fewer than 10 patients (`MIN_N`) is set to missing, and the script checks the output contains no patient-level rows or columns before saving.

## Descriptive statistics page

`app_pages/descriptive_stats.py` reads only the two `streamlit_data/` files. Labels, formats, sections and plain-language definitions of every statistic live in `app_utils/descriptive_stats_definitions.py` (single source for the page, its definitions and the downloadable data dictionary; update it when adding a statistic).

- Selection: years, teams, "limit to arrival within 4 hours" toggle, and a pydeck map of teams (hover for details; click to add/remove a team; scroll-zoom disabled).
- Results: tabs for Headline (11 key measures) and each section. All England & Wales is always shown as a reference column. Medians shown with IQR in one cell. "<10" = withheld (fewer than 10 patients, from the `suppressed` column); "–" = not recorded. Definitions under each table.
- Downloads: selected teams/years (all statistics, raw values), all teams and years, and a data dictionary.
- Figures: strip plots of all teams for chosen measures (selected teams in red, national value as dashed line); funnel plots for thrombolysis/thrombectomy rates with 95% and 99.8% control limits, by default widened for overdispersion using Spiegelhalter (2005) additive random effects with z-scores winsorised at 10% (toggle to switch off; no case-mix adjustment); one feature over time; relation between two features with an optional OLS regression line, 95% confidence band, and slope (95% CI), r, R² and p across teams (scipy).

## Thrombolysis decisions page

Uses `streamlit_data/thrombolysis/` from `notebooks/01_thrombolysis_model.ipynb` (thrombolysis decisions model, benchmark teams, prototypes) and `notebooks/02_outcome_model.ipynb` (discharge outcome model). Both models use nine patient characteristics: prior mRS, NIHSS, age, AF on anticoagulants, onset-to-arrival, arrival-to-scan, precise onset known, onset during sleep and diabetes (added December 2026; a sidebar toggle). Prototypes are those of SAMueL-2 with no diabetes. The sidebar is built from `patient_features` in the info file, so adding a feature needs a widget in the sidebar and a retrain of both notebooks.

## Pathway improvements page

Methods are those of the SAMueL-3 notebook `8_clinical_pathway_simulation/01_pathway_improvement.ipynb` (https://github.com/samuel-book/samuel-3), with the same settings (2024-2025, ambulance arrivals, teams with at least 100 admissions, seed 42) except 100 simulation trials per team and scenario (the notebook uses 30). Its modules are copied into `data_processing/pathway_utils/` (without the matplotlib `plotting` module); keep them in step with that repository.

- `data_processing/make_pathway_results.py` (local only; needs the `stroke-outcome` package) runs both models and writes `streamlit_data/pathway/`: `thrombolysis_results.csv`, `thrombectomy_results.csv` (mean and 95% interval across trials by scenario, for all teams combined and each team), `thrombolysis_parameters.csv`, `thrombectomy_parameters.csv` (team parameters as simulated, readable units), `outlier_adjustments.csv` and `pathway_info.json`. Extra inputs in `data/`: `stroke_hospitals_2025.csv`, `inter_hospital_pivoted_time_google_tues11am.csv` (Google road travel times, Tuesday 11am) and `stroke_team_id_map.csv` (copied from the samuel-3 data folders).
- Teams are anonymised with the codes in `stroke_team_id_map.csv` (as on the Thrombolysis decisions page). The script stops if a real team name or a patient-level column would be saved.
- **Outliers:** before simulation, team parameters are pulled in to the Tukey fences (Q1 - 1.5 x IQR, Q3 + 1.5 x IQR; `pathway_utils/outliers.py`). Thrombolysis model: proportions, log-normal time parameters and the benchmark ratio. Thrombectomy model: proportions and time parameters (team estimates only, not pooled fallbacks); thrombectomy rate and arrival-to-puncture fences within MT centres and IVT-only units separately; net delay by the notebook's own 1.5 x IQR cap. Every change is saved and labelled in the app (summary box, note for an affected team, diamonds on the parameter strip plots, full table).
- Results are for patients arriving by ambulance only (as in SAMueL-2); the page states this, with the ambulance share of all admissions, in the intro, the team section, each results tab and the methods, and all labels say "ambulance admissions".
- Teams are split by whether they provide thrombectomy themselves: results are also saved for all thrombectomy centres and all IVT-only units combined (same weighting as the all-teams summary, combined within each trial), parameter plots are coloured by team type, and the team selector lists teams by type. Selecting a team shows a "Possible improvements" panel: what each change means for that team (current value to scenario target) and the gain from each change alone and from all changes together.
- The app does not run simulations: it only reads the files above, so no new app packages are needed.
