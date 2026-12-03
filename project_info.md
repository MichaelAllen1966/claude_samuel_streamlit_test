# SAMueL-3 StreamLit

## Background

You will build a streamlit web app, based on the latest documentation: https://docs.streamlit.io/

This document will be updated to include information on the project as you build the app.

This will be a new StreamLit web app loosed basely on the following:

Live app: https://stroke-predictions.streamlit.app/Thrombolysis_decisions
GitHub: https://github.com/samuel-book/streamlit_combo_stroke

With SAMueL-3 StreamLit I want to combine everything in a single repo.

## Data confidentiality

The Data directory will only be available locally - for processing raw data to summary tables that the StreamLit app can have access to (and can be public on GitHub). No individual patient data must ever be available on GitHub or in the StreamLit app. The streamlit app, when running cannot use this directory.

You may use, and publish the streamlit_data directory. This will be aggregated data analysis, or background models, that the App may use directly. Always check, before saving to this folder, that no individual patient data is transferred to the streamlit_data directory.

## Updating Git and GitHub

You may add, commit, push and merge changes to Git and GitHub. Always check no individual patient data is added to Git or GitHub. 

## Main pages

There will be four main pages:

1. Descriptive stats for all teams
2. Comparison of thrombolysis decisions between teams
3. Pathway improvements
4. Health Economics

## Environment

The environment file is env.yml. This will need to be updated as new packages are added. When installign a new pacvkage, update the list and add version numbers to all packages.

## App structure

Multipage app using `st.navigation` / `st.Page` (Streamlit 1.67).

```
app.py                           # Entry point: page config and navigation
app_pages/
    descriptive_stats.py         # 1. Descriptive stats for all teams
    thrombolysis_decisions.py    # 2. Comparison of thrombolysis decisions between teams
    pathway_improvements.py      # 3. Pathway improvements
    health_economics.py          # 4. Health Economics
```

Pages are in `app_pages/` (not `pages/`) to avoid Streamlit's older automatic page discovery.

Run locally: `conda activate sam3-streamlit` then `streamlit run app.py`.

Status: all four pages are placeholders.
