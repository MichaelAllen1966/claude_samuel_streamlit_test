"""Page 1: Descriptive statistics for stroke teams.

Reads aggregated tables from streamlit_data/, made locally by
data_processing/make_descriptive_stats.py. No patient-level data is used.
"""

from pathlib import Path

import altair as alt
import pandas as pd
import pydeck as pdk
import streamlit as st

DATA_DIR = Path(__file__).resolve().parents[1] / "streamlit_data"
NATIONAL = "All England & Wales"

# Map colours (RGB)
COLOUR_SELECTED = [214, 39, 40]
COLOUR_MT_CENTRE = [31, 119, 180]
COLOUR_OTHER = [140, 140, 140]

# (column, label, format, section)
STATS = [
    ("admissions", "Count", "count", "Patients"),
    ("mean_age", "Average age", "num1", "Patients"),
    ("pct_age_80_plus", "Aged 80+", "pct", "Patients"),
    ("pct_male", "Male", "pct", "Patients"),
    ("pct_infarction", "Infarction", "pct", "Patients"),
    ("mean_nihss", "Stroke severity (mean NIHSS)", "num1", "Patients"),
    ("median_nihss", "Stroke severity (median NIHSS)", "num0", "Patients"),
    ("pct_af_anticoagulant", "AF anticoagulants", "pct", "Patients"),
    ("mean_prestroke_mrs", "Average pre-stroke disability (mRS)", "num2", "Patients"),
    ("pct_prestroke_mrs_0_2", "Pre-stroke mRS 0-2", "pct", "Patients"),

    ("pct_onset_known", "Onset known", "pct", "Onset and arrival"),
    ("pct_precise_onset_known", "Precise onset known", "pct", "Onset and arrival"),
    ("pct_onset_during_sleep", "Onset during sleep", "pct", "Onset and arrival"),
    ("pct_arrive_by_ambulance", "Arrive by ambulance", "pct", "Onset and arrival"),
    ("pct_arrive_within_4hrs", "Arrive within 4 hours of known onset", "pct",
     "Onset and arrival"),
    ("median_onset_to_arrival", "Onset-to-arrival time (minutes)", "num0",
     "Onset and arrival"),

    ("median_call_to_ambulance_arrival", "Call-to-ambulance arrival (minutes)",
     "num0", "Ambulance"),
    ("median_ambulance_on_scene", "Ambulance time on scene (minutes)", "num0",
     "Ambulance"),
    ("median_ambulance_travel_to_hospital", "Ambulance travel to hospital (minutes)",
     "num0", "Ambulance"),
    ("median_ambulance_wait_at_hospital", "Ambulance wait at hospital (minutes)",
     "num0", "Ambulance"),

    ("median_arrival_to_scan", "Arrival-to-scan time (minutes)", "num0", "Scan"),
    ("pct_scan_within_4hrs", "Scanned within 4 hours of arrival", "pct", "Scan"),
    ("pct_perfusion_imaging", "Perfusion imaging used", "pct", "Scan"),

    ("pct_thrombolysis", "Thrombolysis (all admissions)", "pct", "Thrombolysis"),
    ("pct_thrombolysis_infarction", "Thrombolysis (infarctions)", "pct",
     "Thrombolysis"),
    ("pct_thrombolysis_infarction_4hrs",
     "Thrombolysis (infarctions arriving within 4 hours)", "pct", "Thrombolysis"),
    ("median_scan_to_thrombolysis", "Scan-to-thrombolysis time (minutes)", "num0",
     "Thrombolysis"),
    ("median_arrival_to_thrombolysis", "Arrival-to-thrombolysis time (minutes)",
     "num0", "Thrombolysis"),
    ("q25_arrival_to_thrombolysis", "Arrival-to-thrombolysis, lower quartile (minutes)",
     "num0", "Thrombolysis"),
    ("q75_arrival_to_thrombolysis", "Arrival-to-thrombolysis, upper quartile (minutes)",
     "num0", "Thrombolysis"),
    ("median_onset_to_thrombolysis", "Onset-to-thrombolysis time (minutes)", "num0",
     "Thrombolysis"),
    ("pct_thrombolysis_haemorrhage", "Haemorrhage after thrombolysis", "pct",
     "Thrombolysis"),

    ("pct_thrombectomy", "Thrombectomy (all admissions)", "pct", "Thrombectomy"),
    ("pct_thrombectomy_infarction", "Thrombectomy (infarctions)", "pct",
     "Thrombectomy"),
    ("pct_thrombectomy_lvo", "Thrombectomy (recorded large vessel occlusion)", "pct",
     "Thrombectomy"),
    ("pct_thrombectomy_transferred", "Thrombectomy with inter-hospital transfer",
     "pct", "Thrombectomy"),
    ("median_arrival_to_thrombectomy_referral",
     "Arrival-to-thrombectomy referral (minutes)", "num0", "Thrombectomy"),
    ("median_arrival_to_thrombectomy", "Arrival-to-thrombectomy time (minutes)",
     "num0", "Thrombectomy"),
    ("q25_arrival_to_thrombectomy", "Arrival-to-thrombectomy, lower quartile (minutes)",
     "num0", "Thrombectomy"),
    ("q75_arrival_to_thrombectomy", "Arrival-to-thrombectomy, upper quartile (minutes)",
     "num0", "Thrombectomy"),
    ("median_onset_to_thrombectomy", "Onset-to-thrombectomy time (minutes)", "num0",
     "Thrombectomy"),
    ("median_transfer_time", "Inter-hospital transfer time (minutes)", "num0",
     "Thrombectomy"),

    ("pct_death", "Death", "pct", "Outcomes"),
    ("mean_discharge_mrs", "Average discharge disability (mRS)", "num2", "Outcomes"),
    ("mean_increased_disability", "Increased disability due to stroke (mRS)", "num2",
     "Outcomes"),
    ("pct_discharge_mrs_0_2", "Discharge mRS 0-2", "pct", "Outcomes"),
    ("pct_discharge_mrs_5_6", "Discharge mRS 5-6", "pct", "Outcomes"),
    ("median_length_of_stay", "Length of stay (days)", "num0", "Outcomes"),
]
LABELS = {col: label for col, label, _, _ in STATS}
FORMATS = {col: fmt for col, _, fmt, _ in STATS}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@st.cache_data
def load_data():
    stats = pd.read_csv(DATA_DIR / "descriptive_stats.csv", dtype={"year": str})
    teams = pd.read_csv(DATA_DIR / "stroke_team_locations.csv")
    return stats, teams


def format_value(value, fmt):
    if pd.isna(value):
        return ""
    if fmt == "pct":
        return f"{value:.1f}%"
    if fmt == "count":
        return f"{value:,.0f}"
    decimals = int(fmt[-1])
    return f"{value:.{decimals}f}"


def results_table(stats, groups, years):
    """Statistics as rows, one column per selected group and year."""
    indexed = stats.set_index(["group", "year"])
    table = pd.DataFrame({
        "Section": [section for _, _, _, section in STATS],
        "Statistic": [label for _, label, _, _ in STATS],
    })
    raw = table.copy()
    for group in groups:
        for year in years:
            if (group, year) not in indexed.index:
                continue
            row = indexed.loc[(group, year)]
            name = f"{group} ({year})"
            raw[name] = [row[col] for col, _, _, _ in STATS]
            table[name] = [format_value(row[col], fmt) for col, _, fmt, _ in STATS]
    return table, raw


# ---------------------------------------------------------------------------
# Map
# ---------------------------------------------------------------------------

def toggle_team_from_map(map_key):
    """Add or remove a clicked team from the selection, then reset the map."""
    state = st.session_state.get(map_key)
    if state is not None:
        objects = state["selection"]["objects"].get("teams", [])
        selected = list(st.session_state["selected_groups"])
        for obj in objects:
            team = obj["stroke_team"]
            if team in selected:
                selected.remove(team)
            else:
                selected.append(team)
        st.session_state["selected_groups"] = selected
    # A new key clears the map's own selection, so the next click is fresh
    st.session_state["map_version"] += 1


def team_map(teams, stats, selected):
    """Map of stroke teams: hover for details, click to select."""
    team_stats = stats[stats["group_type"] == "team"].set_index("group")
    data = teams.copy()
    for col in ["admissions", "pct_thrombolysis", "pct_thrombectomy"]:
        values = data["stroke_team"].map(team_stats[col])
        data[col + "_txt"] = [format_value(v, FORMATS[col]) or "n/a" for v in values]
    data["role"] = data["thrombectomy_centre"].map(
        {1: "Thrombectomy centre", 0: "No thrombectomy on site"})
    data["colour"] = [
        COLOUR_SELECTED if team in selected
        else COLOUR_MT_CENTRE if centre == 1 else COLOUR_OTHER
        for team, centre in zip(data["stroke_team"], data["thrombectomy_centre"])
    ]

    layer = pdk.Layer(
        "ScatterplotLayer",
        id="teams",
        data=data,
        get_position=["longitude", "latitude"],
        get_fill_color="colour",
        get_line_color=[255, 255, 255],
        stroked=True,
        line_width_min_pixels=1,
        get_radius=5000,
        radius_min_pixels=5,
        radius_max_pixels=14,
        pickable=True,
        auto_highlight=True,
    )
    tooltip = {
        "html": (
            "<b>{stroke_team}</b><br/>{city}<br/>{role}<br/>"
            "Admissions: {admissions_txt}<br/>"
            "Thrombolysis: {pct_thrombolysis_txt}<br/>"
            "Thrombectomy: {pct_thrombectomy_txt}"
        ),
        "style": {"fontSize": "12px"},
    }
    deck = pdk.Deck(
        layers=[layer],
        initial_view_state=pdk.ViewState(latitude=52.6, longitude=-2.4, zoom=5.8),
        # No scroll-to-zoom, so scrolling the page over the map scrolls the page
        views=[pdk.View(type="MapView", controller={"scrollZoom": False})],
        map_provider="carto",
        map_style=pdk.map_styles.CARTO_LIGHT,
        tooltip=tooltip,
    )
    map_key = f"team_map_{st.session_state['map_version']}"
    st.pydeck_chart(
        deck,
        height=520,
        key=map_key,
        on_select=lambda: toggle_team_from_map(map_key),
        selection_mode="single-object",
    )


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

stats_all, teams = load_data()
all_years = sorted(stats_all["year"].unique(), key=lambda y: (" to " not in y, y))
countries = sorted(stats_all.loc[stats_all["group_type"] == "country", "group"].unique())
team_names = sorted(teams["stroke_team"])
group_options = [NATIONAL] + countries + team_names

st.session_state.setdefault("selected_groups", [NATIONAL])
st.session_state.setdefault("map_version", 0)

st.title("Descriptive statistics")
st.markdown(
    "Compare stroke teams' performance, including the use and timing of "
    "thrombolysis and thrombectomy, and the characteristics of their patients."
)

st.header("Select stroke team data")
st.markdown("Select teams using the drop-down list, or by clicking on teams on the map.")

col_years, col_toggle = st.columns([3, 1], vertical_alignment="bottom")
years = col_years.multiselect("Select year(s)", all_years, default=[all_years[0]])
limit_4hrs = col_toggle.toggle("Limit to arrival within 4 hours")
st.multiselect("Select team(s)", group_options, key="selected_groups")

subset = "arrive_4hrs" if limit_4hrs else "all"
stats = stats_all[stats_all["subset"] == subset]
selected = st.session_state["selected_groups"]

map_year = years[0] if years else all_years[0]
team_map(teams, stats[stats["year"] == map_year], selected)
st.caption(
    f"Hover over a team for details ({map_year}); click a team to add or remove it. "
    ":red[●] selected   :blue[●] thrombectomy centre   :gray[●] other stroke team"
)

st.header("Results")
if not selected or not years:
    st.info("Select at least one team and one year.")
else:
    table, raw = results_table(stats, selected, years)
    st.dataframe(table, hide_index=True, height=35 * (len(table) + 1) + 3,
                 width="stretch")
    st.caption(
        "Times are medians; other values are means. Blank cells: fewer than "
        "10 patients, or not recorded."
    )
    st.download_button("Download this table as .csv",
                       raw.to_csv(index=False).encode("utf-8"),
                       file_name="descriptive_statistics.csv", mime="text/csv")

# One feature over time
st.header("One feature over time")
feature = st.selectbox("Pick a feature to plot", list(LABELS),
                       format_func=LABELS.get, key="feature_time")
single_years = [y for y in all_years if " to " not in y]
over_time = stats[stats["group"].isin(selected) & stats["year"].isin(single_years)]
if over_time.empty:
    st.info("Select at least one team.")
else:
    chart = alt.Chart(over_time).mark_line(point=True).encode(
        x=alt.X("year:O", title="Year"),
        y=alt.Y(f"{feature}:Q", title=LABELS[feature]),
        color=alt.Color("group:N", title=None, legend=alt.Legend(orient="bottom")),
        tooltip=["group", "year", alt.Tooltip(f"{feature}:Q", title=LABELS[feature])],
    )
    st.altair_chart(chart, width="stretch")

# Relation between two features
st.header("Relation between two features")
st.markdown("Compare two features across stroke teams. Selected teams are highlighted.")
c1, c2, c3 = st.columns(3)
x_feature = c1.selectbox("Feature for x-axis", list(LABELS), format_func=LABELS.get,
                         index=list(LABELS).index("pct_thrombolysis"))
y_feature = c2.selectbox("Feature for y-axis", list(LABELS), format_func=LABELS.get,
                         index=list(LABELS).index("pct_thrombectomy"))
scatter_year = c3.selectbox("Year", all_years)

scatter = stats[(stats["group_type"] == "team") & (stats["year"] == scatter_year)].copy()
centre = scatter["group"].map(teams.set_index("stroke_team")["thrombectomy_centre"])
scatter["Team type"] = [
    "Selected" if team in selected
    else "Thrombectomy centre" if c == 1 else "Other stroke team"
    for team, c in zip(scatter["group"], centre)
]
chart = alt.Chart(scatter).mark_circle(size=70, opacity=0.8).encode(
    x=alt.X(f"{x_feature}:Q", title=LABELS[x_feature], scale=alt.Scale(zero=False)),
    y=alt.Y(f"{y_feature}:Q", title=LABELS[y_feature], scale=alt.Scale(zero=False)),
    color=alt.Color(
        "Team type:N",
        scale=alt.Scale(
            domain=["Selected", "Thrombectomy centre", "Other stroke team"],
            range=["#d62728", "#1f77b4", "#8c8c8c"],
        ),
        legend=alt.Legend(orient="bottom", title=None),
    ),
    order=alt.Order("Team type:N", sort="descending"),
    tooltip=[
        alt.Tooltip("group:N", title="Team"),
        alt.Tooltip(f"{x_feature}:Q", title=LABELS[x_feature]),
        alt.Tooltip(f"{y_feature}:Q", title=LABELS[y_feature]),
    ],
)
st.altair_chart(chart, width="stretch")

with st.expander("Where do these numbers come from?"):
    st.markdown(
        """
Statistics are calculated from Sentinel Stroke National Audit Programme
(SSNAP) data for stroke teams in England and Wales. Patient-level data never
leaves the secure analysis environment: only summary statistics are used here.

- **Groups**: each stroke team, each country, and all of England & Wales.
- **Limit to arrival within 4 hours**: only patients with a known onset time
  who arrived within 4 hours of stroke onset.
- **Averages**: times are medians; other values are means across patients.
- **Small numbers**: any value based on fewer than 10 patients is not shown.
- **Thrombectomy** is counted against the team that first admitted the
  patient, including patients transferred to another hospital for
  thrombectomy.
"""
    )
