"""Page 1: Descriptive statistics for stroke teams.

Reads aggregated tables from streamlit_data/, made locally by
data_processing/make_descriptive_stats.py. No patient-level data is used.
Statistic labels and definitions are in app_utils/descriptive_stats_definitions.py.
"""

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from scipy import stats as sps

from app_utils.plain_english import show_summary
from app_utils.descriptive_stats_definitions import (
    FUNNEL_RATES,
    HEADLINE_STATS,
    MIN_N,
    NATIONAL,
    SECTIONS,
    STAT_BY_COLUMN,
    STATS,
    STRIP_DEFAULT,
    data_dictionary,
)

# streamlit_data/ is at the project root, one level above app_pages/
DATA_DIR = Path(__file__).resolve().parents[1] / "streamlit_data"

# Colours: map uses RGB lists, charts use hex
RED, BLUE, GREY = "#d62728", "#1f77b4", "#8c8c8c"
COLOUR_SELECTED = [214, 39, 40]
COLOUR_MT_CENTRE = [31, 119, 180]
COLOUR_OTHER = [140, 140, 140]

# Statistics offered in chart selectors, and short labels for chart axes
# (without the "median (IQR)" suffix used in tables)
FEATURES = [s.column for s in STATS]


def chart_label(stat):
    """Axis label for a statistic; median statistics say so, e.g.
    "Median arrival-to-scan time (minutes)"."""
    label = stat.label.replace(": median (IQR)", "")
    if stat.column.startswith("median_") and "median" not in label.lower():
        label = "Median " + label[0].lower() + label[1:]
    return label


LABEL = {s.column: chart_label(s) for s in STATS}


# ---------------------------------------------------------------------------
# Data and formatting
# ---------------------------------------------------------------------------

# Cached, so the CSV files are read once rather than on every rerun
@st.cache_data
def load_data():
    stats = pd.read_csv(DATA_DIR / "descriptive_stats.csv",
                        dtype={"year": str, "suppressed": str})
    stats["suppressed"] = stats["suppressed"].fillna("")
    teams = pd.read_csv(DATA_DIR / "stroke_team_locations.csv")
    return stats, teams


def format_number(value, fmt):
    if fmt == "pct":
        return f"{value:.1f}%"
    if fmt == "count":
        return f"{value:,.0f}"
    return f"{value:.{int(fmt[-1])}f}"


def chart_format(col):
    """d3 number format for a statistic in chart axes and tooltips, matching
    the precision of the tables. Without it Vega shows the stored values in
    full (e.g. 7.00000000), which implies more precision than the data have."""
    fmt = STAT_BY_COLUMN[col].fmt
    if fmt == "count":
        return ",.0f"
    return ".1f" if fmt == "pct" else f".{int(fmt[-1])}f"


def chart_step(col):
    """Smallest meaningful step for a statistic (its last decimal place), so an
    axis is never ticked more finely than the values are recorded."""
    fmt = STAT_BY_COLUMN[col].fmt
    if fmt in ("count", "num0"):
        return 1.0
    return 0.1 if fmt == "pct" else 10.0 ** -int(fmt[-1])


def format_cell(row, stat):
    """Formatted value: "<10" if withheld, "–" if not recorded."""
    # Withheld values (fewer than MIN_N patients) are shown differently from missing ones
    if stat.column in row["suppressed"].split(";"):
        return f"<{MIN_N}"
    value = row[stat.column]
    if pd.isna(value):
        return "–"
    text = format_number(value, stat.fmt)
    # Medians with quartiles are shown as "median (lower-upper quartile)"
    if stat.iqr:
        low, high = (row[c] for c in stat.iqr)
        if pd.notna(low) and pd.notna(high):
            text += f" ({low:.0f}–{high:.0f})"
    return text


def stats_table(columns, stat_list):
    """Statistics as rows; one column per (name, stats row) in columns."""
    table = pd.DataFrame({"Statistic": [s.label for s in stat_list]})
    for name, row in columns:
        table[name] = [format_cell(row, s) for s in stat_list]
    return table


def show_table(table):
    # Height fits all rows, so the table does not scroll internally
    st.dataframe(table, hide_index=True, width="stretch",
                 height=35 * (len(table) + 1) + 3)


def show_definitions(stat_list):
    with st.expander("Definitions"):
        st.markdown("\n".join(f"- **{s.label}**: {s.definition}" for s in stat_list))


# ---------------------------------------------------------------------------
# Map
# ---------------------------------------------------------------------------

def toggle_team_from_map(map_key):
    """Add or remove a clicked team from the selection, then reset the map."""
    state = st.session_state.get(map_key)
    if state is not None:
        # Teams clicked in the "teams" map layer; add each one, or remove it if already selected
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


def team_map(teams, stats_year, selected):
    """Map of stroke teams: hover for details, click to select."""
    # Pre-format tooltip text for each team (pydeck tooltips show plain fields)
    team_rows = stats_year[stats_year["group_type"] == "team"].set_index("group")
    data = teams.copy()
    for col in ["admissions", "pct_thrombolysis", "pct_thrombectomy"]:
        data[col + "_txt"] = [
            format_cell(team_rows.loc[team], STAT_BY_COLUMN[col])
            if team in team_rows.index else "–"
            for team in data["stroke_team"]
        ]
    data["role"] = data["thrombectomy_centre"].map(
        {1: "Thrombectomy centre", 0: "No thrombectomy on site"})
    # Colour: selected (red), thrombectomy centre (blue), other team (grey)
    data["colour"] = [
        COLOUR_SELECTED if team in selected
        else COLOUR_MT_CENTRE if centre == 1 else COLOUR_OTHER
        for team, centre in zip(data["stroke_team"], data["thrombectomy_centre"])
    ]

    # One circle per team; radius in metres, kept within a readable pixel size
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
    # The key changes after each click (see toggle_team_from_map)
    map_key = f"team_map_{st.session_state['map_version']}"
    st.pydeck_chart(
        deck,
        height=520,
        key=map_key,
        on_select=lambda: toggle_team_from_map(map_key),
        selection_mode="single-object",
    )


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def strip_plots(stats_year, selected, measures):
    """One strip of all teams per measure; selected teams and national value marked."""
    teams = stats_year[stats_year["group_type"] == "team"]
    national = stats_year[stats_year["group"] == NATIONAL]
    charts = []
    for col in measures:
        stat = STAT_BY_COLUMN[col]
        data = teams[["group", col]].dropna().rename(columns={col: "value"})
        data["selected"] = data["group"].isin(selected)
        x = alt.X("value:Q", title=None, scale=alt.Scale(zero=False),
                  axis=alt.Axis(grid=False))
        # Random vertical jitter spreads out overlapping teams; the y axis has no meaning
        y = alt.Y("jitter:Q", axis=None, scale=alt.Scale(domain=[-0.2, 1.2]))
        tooltip = [alt.Tooltip("group:N", title="Team"),
                   alt.Tooltip("value:Q", title=LABEL[col], format=chart_format(col))]
        # Other teams in grey, with selected teams drawn on top in red
        base = alt.Chart(data).transform_calculate(jitter="random()")
        others = base.transform_filter("!datum.selected").mark_circle(
            size=30, color=GREY, opacity=0.5).encode(x=x, y=y, tooltip=tooltip)
        chosen = base.transform_filter("datum.selected").mark_circle(
            size=120, color=RED, opacity=1, stroke="white", strokeWidth=1
        ).encode(x=x, y=y, tooltip=tooltip)
        layers = [others, chosen]
        # Dashed line at the national value
        if not national.empty and pd.notna(national[col].iloc[0]):
            layers.append(
                alt.Chart(pd.DataFrame({"value": [national[col].iloc[0]]}))
                .mark_rule(color=BLUE, strokeWidth=2, strokeDash=[4, 3])
                .encode(x="value:Q", tooltip=[alt.Tooltip("value:Q", title=NATIONAL,
                                                          format=".1f")])
            )
        charts.append(alt.layer(*layers).properties(
            width=760, height=60,
            title=alt.TitleParams(LABEL[col], anchor="start", fontSize=13)))
    # Stack the strips; each has its own x scale
    return alt.vconcat(*charts, spacing=18).resolve_scale(x="independent")


def overdispersion(rate, target, n):
    """Spiegelhalter (2005) additive random-effects overdispersion.

    rate: team proportions; target: national proportion; n: team denominators.
    Estimates the overdispersion factor phi from z-scores winsorised at the
    10th and 90th percentiles, then the between-team variance tau^2, which is
    added to each team's sampling variance when drawing control limits.
    Returns (phi, tau2); tau2 is 0 if there is no overdispersion.
    """
    # Binomial sampling variance of each team's rate if it equalled the target
    s2 = target * (1 - target) / n
    z = (rate - target) / np.sqrt(s2)
    # Winsorise z-scores at the 10th and 90th percentiles so outlying teams do not inflate phi
    z_low, z_high = np.percentile(z, [10, 90])
    phi = np.mean(np.clip(z, z_low, z_high) ** 2)
    k = len(z)
    # Spiegelhalter's moment estimate of the between-team variance tau^2, with inverse-variance weights
    w = 1 / s2
    tau2 = (k * phi - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum())
    return phi, max(tau2, 0.0)


def funnel_plot(stats_year, selected, rate_col, adjust=True):
    """Team rates against their denominator, with control limits around the
    national rate, optionally widened for overdispersion. Returns the chart,
    the number of teams in each position, and (phi, tau2)."""
    denom_col = FUNNEL_RATES[rate_col]
    teams = stats_year[stats_year["group_type"] == "team"][
        ["group", rate_col, denom_col]].dropna()
    national = stats_year.loc[stats_year["group"] == NATIONAL, rate_col].iloc[0] / 100
    phi, tau2 = overdispersion(teams[rate_col] / 100, national, teams[denom_col])
    # With the toggle off, the limits reflect chance alone
    if not adjust:
        tau2 = 0.0

    # Control limits: national rate +/- z * sqrt(sampling variance + tau^2)
    n = np.linspace(max(MIN_N, 0.8 * teams[denom_col].min()),
                    teams[denom_col].max() * 1.05, 300)
    se = np.sqrt(national * (1 - national) / n + tau2)
    # Upper and lower 95% and 99.8% limit lines, kept within 0-100%
    limits = pd.concat([
        pd.DataFrame({"n": n, "rate": 100 * np.clip(national + sign * z * se, 0, 1),
                      "limit": label, "line": f"{label} {sign}"})
        for z, label in [(1.96, "95% limits"), (3.09, "99.8% limits")]
        for sign in (-1, 1)
    ])

    # Classify each team against the limits
    # Classify each team by its z-score against the (adjusted) limits
    team_se = np.sqrt(national * (1 - national) / teams[denom_col] + tau2)
    z = (teams[rate_col] / 100 - national) / team_se
    teams["position"] = np.select(
        [z > 3.09, z > 1.96, z < -3.09, z < -1.96],
        ["Above 99.8% limit", "Above 95% limit", "Below 99.8% limit",
         "Below 95% limit"], default="Within limits")
    teams["selected"] = teams["group"].isin(selected)

    # Layers: limit lines, national rate, team points, and labels for selected teams
    denom_label = LABEL[denom_col]
    x = alt.X(f"{denom_col}:Q", title=denom_label)
    lines = alt.Chart(limits).mark_line(color="#555555", strokeWidth=1).encode(
        x=alt.X("n:Q", title=denom_label),
        y=alt.Y("rate:Q", title=f"{LABEL[rate_col]} (%)"),
        detail="line:N",
        strokeDash=alt.StrokeDash(
            "limit:N", scale=alt.Scale(domain=["95% limits", "99.8% limits"],
                                       range=[[5, 3], [1, 0]]),
            legend=alt.Legend(title=None, orient="bottom")),
    )
    national_rule = alt.Chart(pd.DataFrame({"rate": [100 * national]})).mark_rule(
        color=BLUE, strokeWidth=1.5).encode(y="rate:Q")
    positions = ["Above 99.8% limit", "Above 95% limit", "Within limits",
                 "Below 95% limit", "Below 99.8% limit"]
    points = alt.Chart(teams).mark_circle(opacity=0.85).encode(
        x=x,
        y=alt.Y(f"{rate_col}:Q"),
        color=alt.Color("position:N", title=None,
                        scale=alt.Scale(domain=positions,
                                        range=["#2166ac", "#67a9cf", GREY,
                                               "#ef8a62", "#b2182b"]),
                        legend=alt.Legend(orient="bottom")),
        size=alt.condition("datum.selected", alt.value(160), alt.value(45)),
        stroke=alt.condition("datum.selected", alt.value("black"), alt.value(None)),
        tooltip=[alt.Tooltip("group:N", title="Team"),
                 alt.Tooltip(f"{denom_col}:Q", title=denom_label, format=","),
                 alt.Tooltip(f"{rate_col}:Q", title=f"{LABEL[rate_col]} (%)",
                             format=".1f"),
                 alt.Tooltip("position:N", title="Position")],
    )
    labels = alt.Chart(teams[teams["selected"]]).mark_text(
        align="left", dx=8, fontSize=11, fontWeight="bold").encode(
        x=x, y=alt.Y(f"{rate_col}:Q"), text="group:N")
    chart = alt.layer(lines, national_rule, points, labels).properties(height=430)
    counts = teams["position"].value_counts()
    return chart, counts, (phi, tau2)


def regression(data, x_col, y_col):
    """Ordinary least squares fit of y on x across teams (each team weighted
    equally). Returns the fit, number of teams, and the line with a 95%
    confidence band for the mean."""
    d = data[[x_col, y_col]].dropna()
    n = len(d)
    if n < 3 or d[x_col].nunique() < 2:
        return None, n, None
    # Ordinary least squares, each team weighted equally
    fit = sps.linregress(d[x_col], d[y_col])
    xs = np.linspace(d[x_col].min(), d[x_col].max(), 100)
    predicted = fit.intercept + fit.slope * d[x_col]
    # 95% confidence band for the fitted line (the mean), from the residual standard error
    resid_se = np.sqrt(((d[y_col] - predicted) ** 2).sum() / (n - 2))
    sxx = ((d[x_col] - d[x_col].mean()) ** 2).sum()
    se_mean = resid_se * np.sqrt(1 / n + (xs - d[x_col].mean()) ** 2 / sxx)
    t = sps.t.ppf(0.975, n - 2)
    line = pd.DataFrame({"x": xs, "fit": fit.intercept + fit.slope * xs})
    line["lower"] = line["fit"] - t * se_mean
    line["upper"] = line["fit"] + t * se_mean
    return fit, n, line


def format_p(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

# Options for the year and team selectors; the all-years label sorts first
stats_all, teams = load_data()
all_years = sorted(stats_all["year"].unique(), key=lambda y: (" to " not in y, y))
countries = sorted(stats_all.loc[stats_all["group_type"] == "country", "group"].unique())
team_names = sorted(teams["stroke_team"])
group_options = [NATIONAL] + countries + team_names

# The team selection persists across reruns; map_version resets the map after each click
st.session_state.setdefault("selected_groups", [NATIONAL])
st.session_state.setdefault("map_version", 0)

st.title("Descriptive statistics")
# Plain English summary first; it replaces the page's own introduction
show_summary("descriptive_stats")
st.markdown(
    "**How to use this page.** 1) Choose years and stroke teams below, or click "
    "teams on the map. 2) Read the tables: England & Wales is always shown, for "
    "comparison. 3) Use the charts further down to see where teams sit among all "
    "teams, whether differences are more than chance, how measures change over "
    "time, and how two measures relate."
)

# --- Selection ---------------------------------------------------------------
st.header("Select stroke team data")

col_years, col_toggle = st.columns([3, 1], vertical_alignment="bottom")
years = col_years.multiselect("Select year(s)", all_years, default=[all_years[0]])
limit_4hrs = col_toggle.toggle(
    "Limit to arrival within 4 hours",
    help="Only patients with a known onset time who arrived within 4 hours of "
         "onset: the patients who could be considered for thrombolysis.")
st.multiselect("Select team(s): choose from the drop-down list, or click teams on the map",
               group_options, key="selected_groups")

# Filter to the chosen subset; the map and figures use the first selected year
subset = "arrive_4hrs" if limit_4hrs else "all"
stats = stats_all[stats_all["subset"] == subset]
selected = st.session_state["selected_groups"]
focus_year = years[0] if years else all_years[0]
stats_focus = stats[stats["year"] == focus_year]

team_map(teams, stats_focus, selected)
st.caption(
    f"Hover over a team for details ({focus_year}); click a team to add or remove it. "
    ":red[●] selected   :blue[●] thrombectomy centre   :gray[●] other stroke team"
)

# --- Results table -----------------------------------------------------------
st.header("Results")
# Nothing to show without a year
if not years:
    st.info("Select at least one year.")
    st.stop()

# England & Wales is always shown first, as a reference
table_groups = [NATIONAL] + [g for g in selected if g != NATIONAL]
# One table column per selected group and year (skipping combinations with no data)
indexed = stats.set_index(["group", "year"])
columns = [(f"{g} ({y})", indexed.loc[(g, y)])
           for g in table_groups for y in years if (g, y) in indexed.index]

# Headline tab, then one tab per section, each with its definitions
tabs = st.tabs(["Headline"] + SECTIONS)
with tabs[0]:
    show_table(stats_table(columns, HEADLINE_STATS))
    show_definitions(HEADLINE_STATS)
for tab, section in zip(tabs[1:], SECTIONS):
    with tab:
        section_stats = [s for s in STATS if s.section == section]
        show_table(stats_table(columns, section_stats))
        show_definitions(section_stats)

st.caption(
    f"{NATIONAL} is always shown for reference. Times are medians; other values "
    f"are means. IQR = interquartile range (middle 50% of patients). "
    f"<{MIN_N} = withheld because based on fewer than {MIN_N} patients; "
    f"– = not recorded."
)

# --- Downloads ---------------------------------------------------------------
# Downloads contain raw values, not the formatted text shown in the tables
selected_rows = stats[stats["group"].isin(table_groups) & stats["year"].isin(years)]
d1, d2, d3 = st.columns(3)
d1.download_button(
    "Download this table (.csv)",
    selected_rows.to_csv(index=False).encode("utf-8"),
    file_name="descriptive_statistics_selected.csv", mime="text/csv",
    help="All statistics for the selected teams and years, one row per team-year.")
d2.download_button(
    "Download all teams and years (.csv)",
    stats_all.to_csv(index=False).encode("utf-8"),
    file_name="descriptive_statistics_all.csv", mime="text/csv",
    help="Every team, country and year, for all admissions and arrivals "
         "within 4 hours.")
d3.download_button(
    "Download data dictionary (.csv)",
    data_dictionary().to_csv(index=False).encode("utf-8"),
    file_name="descriptive_statistics_dictionary.csv", mime="text/csv",
    help="Definition of every column in the downloaded files.")

# --- How do teams compare? ---------------------------------------------------
st.header("How do selected teams compare?")
st.markdown(
    f"Each dot is a stroke team ({focus_year}). Selected teams are :red[red]; "
    f"the :blue[dashed blue line] is the value for {NATIONAL}. Use this to see "
    f"where a team sits among all teams for each measure."
)
measures = st.multiselect("Measures to show", FEATURES, default=STRIP_DEFAULT,
                          format_func=LABEL.get)
if measures:
    st.altair_chart(strip_plots(stats_focus, selected, measures))

# --- Funnel plot -------------------------------------------------------------
st.header("Funnel plot: are differences more than chance?")
st.markdown(
    "**How to read it.** A team above the upper outer (99.8%) line has an observed "
    "value more than expected, and a team below the lower line less, even "
    "allowing for chance and typical variation between teams. Teams between the "
    "lines are within the expected range."
)
st.markdown(
    "Each team's rate is plotted against its number of patients, around the "
    f"{NATIONAL} rate. Small teams vary more by chance, so the limits are wider "
    "on the left. **Overdispersion** is when teams' rates vary more than chance "
    "alone would produce, because real differences between teams (such as how "
    "services are organised, or the patients they serve) add to random variation. "
    "By default the limits are widened to allow for this typical variation, "
    "estimated from the spread of all teams' rates. Teams outside the 99.8% limits "
    "are then unusual even allowing for it. Differences in patient mix are not "
    "accounted for."
)
c1, c2 = st.columns([3, 2], vertical_alignment="bottom")
rate_col = c1.selectbox("Rate", list(FUNNEL_RATES), format_func=LABEL.get)
adjust = c2.toggle("Allow for variation between teams (overdispersion)", value=True,
                   help="Spiegelhalter (2005) additive random-effects method, with "
                        "z-scores winsorised at 10%. Turn off for limits based on "
                        "chance alone.")
# Draw the funnel plot and count the teams outside the limits
chart, counts, (phi, tau2) = funnel_plot(stats_focus, selected, rate_col, adjust)
st.altair_chart(chart, width="stretch")
above = int(counts.get("Above 99.8% limit", 0))
below = int(counts.get("Below 99.8% limit", 0))
adjustment = (
    f"Limits widened for overdispersion (φ = {phi:.1f}; between-team SD = "
    f"{100 * np.sqrt(tau2):.1f} percentage points)."
    if adjust and tau2 > 0 else
    f"Limits from chance alone (overdispersion φ = {phi:.1f}; "
    f"values well above 1 mean more variation than chance explains)."
)
st.caption(
    f"{focus_year}: {above} team{'' if above == 1 else 's'} above and {below} "
    f"team{'' if below == 1 else 's'} below the 99.8% limits, "
    f"out of {int(counts.sum())} teams. {adjustment} Selected teams are outlined "
    f"and labelled."
)

# Footnote explaining overdispersion and how the limits are adjusted, with references
st.caption(
    "**About overdispersion.** Funnel plot limits assume every team has the same "
    "underlying rate, so that differences between teams are due to chance alone. In "
    "practice, stroke teams differ in ways the plot does not adjust for, such as "
    "patient mix, how services are organised, and local recording practice. Their "
    "rates are therefore more spread out than chance predicts (overdispersion), and "
    "with chance-only limits many teams fall outside them. The overdispersion factor "
    "φ compares the observed spread with the spread expected from chance: φ = 1 "
    "means chance alone, and larger values mean more spread.\n\n"
    "Following Spiegelhalter (2005), φ is estimated from the teams' z-scores after "
    "winsorising (pulling in) the most extreme 10% at each end, so that genuinely "
    "unusual teams do not inflate it. The resulting between-team variance τ² is "
    "added to each team's chance variance (an additive random-effects model), so "
    "the limits are: national rate ± z × √(p(1 − p)/n + τ²), with z = 1.96 for 95% "
    "and 3.09 for 99.8% limits. This widens the limits most for large teams, whose "
    "chance variation is small. A team outside these limits is unusual compared "
    "with the typical variation between teams, not just compared with chance.\n\n"
    "References: Spiegelhalter DJ. Funnel plots for comparing institutional "
    "performance. *Statistics in Medicine* 2005;24:1185–1202 "
    "(https://doi.org/10.1002/sim.1970). Spiegelhalter DJ. Handling "
    "over-dispersion of performance indicators. *Quality and Safety in Health "
    "Care* 2005;14:347–351 (https://doi.org/10.1136/qshc.2005.013755)."
)

# --- One feature over time -----------------------------------------------------
st.header("One feature over time")
st.markdown(
    f"How a measure has changed from year to year, for {NATIONAL} and the selected "
    f"teams. Choose the measure below; hover over a dot to see its value."
)
feature = st.selectbox("Pick a feature to plot", FEATURES, format_func=LABEL.get,
                       key="feature_time")
# The line chart uses single years only (not all years combined)
single_years = [y for y in all_years if " to " not in y]
over_time = stats[stats["group"].isin(table_groups) & stats["year"].isin(single_years)]
# Let the y-axis fit the data rather than start at 0 (a zero baseline squashes
# year-to-year changes into a flat line), but pad it by at least two recorded
# steps each side. Without padding, values that barely change (or not at all,
# e.g. a median stay of 7 days every year) get an axis ticked in fractions
# finer than the data are recorded.
step = chart_step(feature)
values = over_time[feature].dropna()
low, high = (values.min(), values.max()) if len(values) else (0, 1)
pad = max(0.1 * (high - low), 2 * step)
chart = alt.Chart(over_time).mark_line(
    # Filled dots the same size as the scatter plot below, so they are easy
    # to hover over
    point=alt.OverlayMarkDef(filled=True, size=70)).encode(
    # Horizontal year labels: there are only a few years, so they fit without rotating
    x=alt.X("year:O", title="Year", axis=alt.Axis(labelAngle=0)),
    y=alt.Y(f"{feature}:Q", title=LABEL[feature],
            scale=alt.Scale(zero=False, nice=True, domain=[low - pad, high + pad]),
            axis=alt.Axis(format=chart_format(feature), tickMinStep=step)),
    color=alt.Color("group:N", title=None, legend=alt.Legend(orient="bottom")),
    tooltip=["group", "year", alt.Tooltip(f"{feature}:Q", title=LABEL[feature],
                                          format=chart_format(feature))],
)
st.altair_chart(chart, width="stretch")
# Flag the cropped axis so small changes are not over-read
st.caption("The y-axis does not start at zero, so it shows changes between years more clearly.")

# --- Relation between two features --------------------------------------------
st.header("Relation between two features")
st.markdown(
    "Each dot is a stroke team. Use this to see whether two measures go together: "
    "for example, whether teams that use more thrombolysis also use more "
    "thrombectomy. A line sloping upwards means teams with higher values on the "
    "x-axis tend to have higher values on the y-axis. This shows association "
    "between teams, not cause and effect. Selected teams are highlighted."
)
c1, c2, c3 = st.columns(3)
x_feature = c1.selectbox("Feature for x-axis", FEATURES, format_func=LABEL.get,
                         index=FEATURES.index("pct_thrombolysis"))
y_feature = c2.selectbox("Feature for y-axis", FEATURES, format_func=LABEL.get,
                         index=FEATURES.index("pct_thrombectomy"))
scatter_year = c3.selectbox("Year", all_years)
show_fit = st.toggle("Show regression line", value=True)

# Teams only, for the chosen year, coloured as selected / thrombectomy centre / other
scatter = stats[(stats["group_type"] == "team") & (stats["year"] == scatter_year)].copy()
centre = scatter["group"].map(teams.set_index("stroke_team")["thrombectomy_centre"])
scatter["Team type"] = [
    "Selected" if team in selected
    else "Thrombectomy centre" if c == 1 else "Other stroke team"
    for team, c in zip(scatter["group"], centre)
]
x_title, y_title = LABEL[x_feature], LABEL[y_feature]
points = alt.Chart(scatter).mark_circle(size=70, opacity=0.8).encode(
    x=alt.X(f"{x_feature}:Q", title=x_title, scale=alt.Scale(zero=False)),
    y=alt.Y(f"{y_feature}:Q", title=y_title, scale=alt.Scale(zero=False)),
    color=alt.Color(
        "Team type:N",
        scale=alt.Scale(domain=["Selected", "Thrombectomy centre", "Other stroke team"],
                        range=[RED, BLUE, GREY]),
        legend=alt.Legend(orient="bottom", title=None),
    ),
    order=alt.Order("Team type:N", sort="descending"),
    tooltip=[
        alt.Tooltip("group:N", title="Team"),
        alt.Tooltip(f"{x_feature}:Q", title=x_title, format=chart_format(x_feature)),
        alt.Tooltip(f"{y_feature}:Q", title=y_title, format=chart_format(y_feature)),
    ],
)
# Add the regression band, line and R-squared/p label when requested
layers = [points]
fit, n_fit, line = regression(scatter, x_feature, y_feature) if show_fit else (None, 0, None)
if fit is not None:
    x_enc = alt.X("x:Q", title=x_title, scale=alt.Scale(zero=False))
    band = alt.Chart(line).mark_area(color="#555555", opacity=0.15).encode(
        x=x_enc, y=alt.Y("lower:Q", title=y_title), y2="upper:Q")
    fit_line = alt.Chart(line).mark_line(color="#333333", strokeWidth=2).encode(
        x=x_enc, y=alt.Y("fit:Q", title=y_title))
    fit_label = alt.Chart(pd.DataFrame({
        "label": [f"R² = {fit.rvalue ** 2:.2f}, {format_p(fit.pvalue)} (n = {n_fit} teams)"]
    })).mark_text(align="left", baseline="top", fontSize=13, fontWeight="bold",
                  color="#333333").encode(text="label:N", x=alt.value(8), y=alt.value(6))
    layers = [band, fit_line, points, fit_label]
st.altair_chart(alt.layer(*layers), width="stretch")

if fit is not None:
    # Slope with its 95% confidence interval, for the caption
    t = sps.t.ppf(0.975, n_fit - 2)
    low, high = fit.slope - t * fit.stderr, fit.slope + t * fit.stderr
    st.caption(
        f"Linear regression across {n_fit} teams ({scatter_year}): {y_title} changes by "
        f"{fit.slope:.3g} (95% CI {low:.3g} to {high:.3g}) for each 1-unit increase in "
        f"{x_title}. r = {fit.rvalue:.2f}, R² = {fit.rvalue ** 2:.2f}, "
        f"{format_p(fit.pvalue)}. Shaded band: 95% confidence interval for the line. "
        f"Each team counts equally; this shows association, not cause and effect."
    )
elif show_fit:
    st.caption("Not enough teams with both values to fit a regression line.")

with st.expander("Where do these numbers come from?"):
    st.markdown(
        f"""
Statistics are calculated from Sentinel Stroke National Audit Programme
(SSNAP) data for stroke teams in England and Wales. Patient-level data never
leaves the secure analysis environment: only summary statistics are used here.

- **Groups**: each stroke team, each country, and all of England & Wales.
- **Limit to arrival within 4 hours**: only patients with a known onset time
  who arrived within 4 hours of stroke onset.
- **Averages**: times are medians; other values are means across patients.
- **Small numbers**: any value based on fewer than {MIN_N} patients is withheld.
- **Thrombectomy** is counted against the team that first admitted the
  patient, including patients transferred to another hospital for
  thrombectomy.
- **Definitions** of every statistic are in the data dictionary download.
"""
    )
