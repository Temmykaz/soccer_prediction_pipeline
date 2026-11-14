import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Five-League Goal Analytics",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent

PREDICTIONS_DIR = ROOT / "data" / "goal_prediction" / "predictions"

PREDICTIONS_FILE = (
    PREDICTIONS_DIR / "five_league_goal_predictions_2627.csv"
)

SCORELINES_FILE = (
    PREDICTIONS_DIR / "five_league_scoreline_probabilities_2627.csv"
)

TEST_RESULTS_FILE = (
    ROOT
    / "models"
    / "goal_prediction"
    / "test_evaluation"
    / "five_league_test_comparison.csv"
)


# ============================================================
# LEAGUE NAMES
# ============================================================

LEAGUE_NAMES = {
    "epl": "Premier League",
    "laliga": "La Liga",
    "bundesliga": "Bundesliga",
    "serie_a": "Serie A",
    "ligue_1": "Ligue 1",
    "Premier League": "Premier League",
    "La Liga": "La Liga",
    "Bundesliga": "Bundesliga",
    "Serie A": "Serie A",
    "Ligue 1": "Ligue 1",
}

LEAGUE_ORDER = [
    "Premier League",
    "La Liga",
    "Bundesliga",
    "Serie A",
    "Ligue 1",
]


# ============================================================
# STYLING
# ============================================================

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.1rem;
        font-weight: 750;
        margin-bottom: 0.15rem;
    }

    .subtitle {
        color: #8b949e;
        margin-bottom: 1.2rem;
    }

    .section-heading {
        font-size: 1.35rem;
        font-weight: 700;
        margin-top: 1rem;
        margin-bottom: 0.5rem;
    }

    .info-panel {
        padding: 15px;
        border-radius: 9px;
        background: rgba(128,128,128,0.10);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data
def load_predictions():

    df = pd.read_csv(PREDICTIONS_FILE)

    df["match_date"] = pd.to_datetime(
        df["match_date"],
        errors="coerce",
    )

    df["league_display"] = (
        df["league"]
        .map(LEAGUE_NAMES)
        .fillna(df["league"])
    )

    return df


@st.cache_data
def load_scorelines():

    df = pd.read_csv(SCORELINES_FILE)

    df["match_date"] = pd.to_datetime(
        df["match_date"],
        errors="coerce",
    )

    df["league_display"] = (
        df["league"]
        .map(LEAGUE_NAMES)
        .fillna(df["league"])
    )

    return df


@st.cache_data
def load_test_results():

    if not TEST_RESULTS_FILE.exists():
        return None

    return pd.read_csv(TEST_RESULTS_FILE)


# ============================================================
# VALIDATE FILES
# ============================================================

if not PREDICTIONS_FILE.exists():

    st.error("Goal prediction file not found.")
    st.code(str(PREDICTIONS_FILE))
    st.stop()


if not SCORELINES_FILE.exists():

    st.error("Scoreline probability file not found.")
    st.code(str(SCORELINES_FILE))
    st.stop()


try:

    predictions = load_predictions()
    scorelines = load_scorelines()

except Exception as error:

    st.error("Unable to load prediction data.")
    st.exception(error)
    st.stop()


REQUIRED_PREDICTIONS = [
    "match_date",
    "home_team",
    "away_team",
    "league",
    "expected_home_goals",
    "expected_away_goals",
    "home_probability",
    "draw_probability",
    "away_probability",
    "most_likely_score",
    "second_most_likely_score",
    "third_most_likely_score",
]

REQUIRED_SCORELINES = [
    "match_date",
    "league",
    "home_team",
    "away_team",
    "home_goals",
    "away_goals",
    "scoreline",
    "probability",
]

missing = [
    column
    for column in REQUIRED_PREDICTIONS
    if column not in predictions.columns
]

missing_scores = [
    column
    for column in REQUIRED_SCORELINES
    if column not in scorelines.columns
]

if missing or missing_scores:

    st.error(
        f"Missing prediction columns: {missing}. "
        f"Missing scoreline columns: {missing_scores}"
    )
    st.stop()


predictions = predictions.dropna(
    subset=["match_date", "home_team", "away_team", "league"]
).copy()

scorelines = scorelines.dropna(
    subset=[
        "match_date",
        "home_team",
        "away_team",
        "league",
        "home_goals",
        "away_goals",
        "probability",
    ]
).copy()


predictions["fixture_id"] = (
    predictions["match_date"].dt.strftime("%Y-%m-%d")
    + "|"
    + predictions["league_display"].astype(str)
    + "|"
    + predictions["home_team"].astype(str)
    + "|"
    + predictions["away_team"].astype(str)
)

predictions = predictions.sort_values(
    ["match_date", "league_display", "home_team"]
).reset_index(drop=True)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">⚽ Five-League Goal Analytics</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'Advanced statistical goal and scoreline analysis | 2026/27'
    '</div>',
    unsafe_allow_html=True,
)

generated = pd.Timestamp(
    PREDICTIONS_FILE.stat().st_mtime,
    unit="s",
)

st.caption(
    f"Predictions last generated: "
    f"{generated.strftime('%d %B %Y, %H:%M')}"
)


# ============================================================
# SIDEBAR FILTERS
# ============================================================

st.sidebar.title("Dashboard Filters")

available_leagues = [
    league for league in LEAGUE_ORDER
    if league in predictions["league_display"].unique()
]

selected_league = st.sidebar.selectbox(
    "Select League",
    ["All Leagues"] + available_leagues,
)

filtered = predictions.copy()

if selected_league != "All Leagues":

    filtered = filtered[
        filtered["league_display"] == selected_league
    ]


if not filtered.empty:

    minimum_date = filtered["match_date"].min().date()
    maximum_date = filtered["match_date"].max().date()

    date_range = st.sidebar.date_input(
        "Match Date Range",
        value=(minimum_date, maximum_date),
        min_value=minimum_date,
        max_value=maximum_date,
    )

    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:

        start_date, end_date = date_range

        filtered = filtered[
            (filtered["match_date"].dt.date >= start_date)
            & (filtered["match_date"].dt.date <= end_date)
        ]

    team_search = st.sidebar.text_input(
        "Search Team",
        placeholder="Enter team name...",
    )

    if team_search.strip():

        mask = (
            filtered["home_team"].str.contains(
                team_search,
                case=False,
                na=False,
            )
            |
            filtered["away_team"].str.contains(
                team_search,
                case=False,
                na=False,
            )
        )

        filtered = filtered[mask]

else:

    team_search = ""


st.sidebar.divider()

st.sidebar.caption(
    "Five independent league-specific goal models"
)


if filtered.empty:

    st.warning("No fixtures match the selected filters.")
    st.stop()


# ============================================================
# OVERVIEW METRICS
# ============================================================

st.markdown(
    '<div class="section-heading">Prediction Overview</div>',
    unsafe_allow_html=True,
)

total_fixtures = len(filtered)

total_leagues = filtered["league_display"].nunique()

average_home = filtered["expected_home_goals"].mean()

average_away = filtered["expected_away_goals"].mean()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Upcoming Fixtures", f"{total_fixtures:,}")

col2.metric("Leagues", total_leagues)

col3.metric("Average Home Goals", f"{average_home:.2f}")

col4.metric("Average Away Goals", f"{average_away:.2f}")


# ============================================================
# TABS
# ============================================================

overview_tab, fixtures_tab, evaluation_tab, methodology_tab = st.tabs(
    [
        "League Overview",
        "Fixture Analysis",
        "Model Evaluation",
        "Methodology",
    ]
)


# ============================================================
# TAB 1: LEAGUE OVERVIEW
# ============================================================

with overview_tab:

    st.subheader("Five-League Comparison")

    league_summary = (
        filtered.groupby("league_display")
        .agg(
            fixtures=("home_team", "count"),
            home_goals=("expected_home_goals", "mean"),
            away_goals=("expected_away_goals", "mean"),
            home_probability=("home_probability", "mean"),
            draw_probability=("draw_probability", "mean"),
            away_probability=("away_probability", "mean"),
        )
        .reset_index()
    )

    league_summary["league_display"] = pd.Categorical(
        league_summary["league_display"],
        categories=LEAGUE_ORDER,
        ordered=True,
    )

    league_summary = league_summary.sort_values(
        "league_display"
    )

    left, right = st.columns(2)

    with left:

        st.markdown("#### Expected Goals by League")

        goal_chart_data = league_summary.melt(
            id_vars="league_display",
            value_vars=["home_goals", "away_goals"],
            var_name="Team",
            value_name="Expected Goals",
        )

        goal_chart_data["Team"] = goal_chart_data["Team"].map(
            {
                "home_goals": "Home",
                "away_goals": "Away",
            }
        )

        fig = px.bar(
            goal_chart_data,
            x="league_display",
            y="Expected Goals",
            color="Team",
            barmode="group",
            text_auto=".2f",
            labels={
                "league_display": "League",
            },
        )

        fig.update_layout(
            xaxis_title="",
            yaxis_title="Expected Goals",
            legend_title="",
        )

        st.plotly_chart(fig, width="stretch")

    with right:

        st.markdown("#### Average Match Outcome Probabilities")

        probability_data = league_summary.melt(
            id_vars="league_display",
            value_vars=[
                "home_probability",
                "draw_probability",
                "away_probability",
            ],
            var_name="Outcome",
            value_name="Probability",
        )

        probability_data["Probability"] *= 100

        probability_data["Outcome"] = probability_data[
            "Outcome"
        ].map(
            {
                "home_probability": "Home Win",
                "draw_probability": "Draw",
                "away_probability": "Away Win",
            }
        )

        fig = px.bar(
            probability_data,
            x="league_display",
            y="Probability",
            color="Outcome",
            barmode="group",
            labels={
                "league_display": "League",
                "Probability": "Probability (%)",
            },
        )

        fig.update_layout(
            xaxis_title="",
            yaxis_title="Probability (%)",
            legend_title="",
        )

        st.plotly_chart(fig, width="stretch")

    st.markdown("#### League Statistics")

    display_summary = league_summary.copy()

    for column in [
        "home_probability",
        "draw_probability",
        "away_probability",
    ]:

        display_summary[column] *= 100

    display_summary = display_summary.rename(
        columns={
            "league_display": "League",
            "fixtures": "Fixtures",
            "home_goals": "Average Home Goals",
            "away_goals": "Average Away Goals",
            "home_probability": "Home Probability %",
            "draw_probability": "Draw Probability %",
            "away_probability": "Away Probability %",
        }
    )

    st.dataframe(
        display_summary.round(2),
        width="stretch",
        hide_index=True,
    )


# ============================================================
# TAB 2: FIXTURE ANALYSIS
# ============================================================

with fixtures_tab:

    st.subheader("Fixture Predictions")

    display = filtered.copy()

    display["Date"] = display["match_date"].dt.strftime(
        "%Y-%m-%d"
    )

    display["Expected Goals"] = (
        display["expected_home_goals"].round(2).astype(str)
        + " - "
        + display["expected_away_goals"].round(2).astype(str)
    )

    display["H/D/A"] = (
        "H "
        + (display["home_probability"] * 100).round(1).astype(str)
        + "% | D "
        + (display["draw_probability"] * 100).round(1).astype(str)
        + "% | A "
        + (display["away_probability"] * 100).round(1).astype(str)
        + "%"
    )

    fixture_table = display[
        [
            "Date",
            "league_display",
            "home_team",
            "away_team",
            "Expected Goals",
            "most_likely_score",
            "second_most_likely_score",
            "third_most_likely_score",
            "H/D/A",
        ]
    ].rename(
        columns={
            "league_display": "League",
            "home_team": "Home Team",
            "away_team": "Away Team",
            "most_likely_score": "Most Likely Score",
            "second_most_likely_score": "Second Score",
            "third_most_likely_score": "Third Score",
        }
    )

    st.dataframe(
        fixture_table,
        width="stretch",
        hide_index=True,
    )

    st.download_button(
        "Download Filtered Predictions CSV",
        data=filtered.drop(
            columns=["fixture_id"],
            errors="ignore",
        ).to_csv(index=False).encode("utf-8"),
        file_name="filtered_goal_predictions_2627.csv",
        mime="text/csv",
    )

    st.divider()

    st.subheader("Individual Fixture Explorer")

    fixture_ids = filtered["fixture_id"].tolist()

    labels = {}

    for _, row in filtered.iterrows():

        labels[row["fixture_id"]] = (
            f'{row["match_date"].strftime("%Y-%m-%d")} | '
            f'{row["league_display"]} | '
            f'{row["home_team"]} vs {row["away_team"]}'
        )

    selected_id = st.selectbox(
        "Select Fixture",
        fixture_ids,
        format_func=lambda value: labels[value],
    )

    selected = filtered[
        filtered["fixture_id"] == selected_id
    ].iloc[0]

    st.markdown(
        f"### {selected['home_team']} vs {selected['away_team']}"
    )

    st.caption(
        f"{selected['league_display']} | "
        f"{selected['match_date'].strftime('%A, %d %B %Y')}"
    )

    a, b, c = st.columns(3)

    a.metric(
        "Expected Home Goals",
        f"{selected['expected_home_goals']:.2f}",
    )

    b.metric(
        "Most Likely Scoreline",
        selected["most_likely_score"],
    )

    c.metric(
        "Expected Away Goals",
        f"{selected['expected_away_goals']:.2f}",
    )

    st.markdown("#### Three Most Likely Scorelines")

    score_columns = st.columns(3)

    score_probability_fields = [
        (
            "most_likely_score",
            "most_likely_score_probability",
        ),
        (
            "second_most_likely_score",
            "second_score_probability",
        ),
        (
            "third_most_likely_score",
            "third_score_probability",
        ),
    ]

    for column, (score_field, probability_field) in zip(
        score_columns,
        score_probability_fields,
    ):

        probability = selected.get(probability_field, 0)

        column.metric(
            str(selected[score_field]),
            f"{probability * 100:.2f}%",
        )

    st.markdown("#### Match Outcome Probabilities")

    outcome_data = pd.DataFrame(
        {
            "Outcome": [
                "Home Win",
                "Draw",
                "Away Win",
            ],
            "Probability": [
                selected["home_probability"] * 100,
                selected["draw_probability"] * 100,
                selected["away_probability"] * 100,
            ],
        }
    )

    fig = px.bar(
        outcome_data,
        x="Outcome",
        y="Probability",
        text_auto=".2f",
    )

    fig.update_layout(
        xaxis_title="",
        yaxis_title="Probability (%)",
        yaxis_range=[0, 100],
        showlegend=False,
    )

    st.plotly_chart(fig, width="stretch")

    st.divider()

    # --------------------------------------------------------
    # SCORELINE HEATMAP
    # --------------------------------------------------------

    st.subheader("Interactive Scoreline Probability Heatmap")

    fixture_scores = scorelines[
        (
            scorelines["league_display"]
            == selected["league_display"]
        )
        &
        (
            scorelines["match_date"]
            == selected["match_date"]
        )
        &
        (
            scorelines["home_team"]
            == selected["home_team"]
        )
        &
        (
            scorelines["away_team"]
            == selected["away_team"]
        )
    ].copy()

    if fixture_scores.empty:

        st.warning(
            "Detailed scoreline probabilities are unavailable."
        )

    else:

        matrix = fixture_scores.pivot_table(
            index="home_goals",
            columns="away_goals",
            values="probability",
            aggfunc="sum",
            fill_value=0,
        )

        matrix = matrix.sort_index().sort_index(
            axis=1
        )

        matrix = matrix.reindex(
            sorted(matrix.columns),
            axis=1,
        )

        matrix = matrix.reindex(
            sorted(matrix.index),
        )

        fig = go.Figure(
            data=go.Heatmap(
                z=matrix.values * 100,
                x=[str(value) for value in matrix.columns],
                y=[str(value) for value in matrix.index],
                colorscale="YlOrRd",
                colorbar={
                    "title": "Probability (%)",
                },
                hovertemplate=(
                    "Home Goals: %{y}<br>"
                    "Away Goals: %{x}<br>"
                    "Probability: %{z:.3f}%"
                    "<extra></extra>"
                ),
            )
        )

        fig.update_layout(
            title="Estimated Scoreline Probability Distribution",
            xaxis_title="Away Team Goals",
            yaxis_title="Home Team Goals",
            height=600,
        )

        st.plotly_chart(fig, width="stretch")

        st.caption(
            "Each cell represents the estimated probability "
            "of one exact scoreline."
        )

        st.markdown("#### Highest Probability Scorelines")

        highest = fixture_scores.nlargest(
            10,
            "probability",
        ).copy()

        highest["Probability (%)"] = (
            highest["probability"] * 100
        )

        highest = highest[
            [
                "scoreline",
                "Probability (%)",
            ]
        ].rename(
            columns={
                "scoreline": "Scoreline",
            }
        )

        st.dataframe(
            highest.round(3),
            width="stretch",
            hide_index=True,
        )


# ============================================================
# TAB 3: MODEL EVALUATION
# ============================================================

with evaluation_tab:

    st.subheader("Independent Test Evaluation")

    st.info(
        "These results compare model performance on historical "
        "test datasets. The test results are not used to select "
        "or tune the deployed models."
    )

    test_results = load_test_results()

    if test_results is None:

        st.warning(
            "The independent test comparison file was not found."
        )

    else:

        required_evaluation_columns = [
            "league",
            "model",
            "home_goals_mae",
            "away_goals_mae",
            "combined_goals_mae",
            "scoreline_log_loss",
            "exact_score_accuracy",
            "test_matches",
        ]

        missing_evaluation = [
            column
            for column in required_evaluation_columns
            if column not in test_results.columns
        ]

        if missing_evaluation:

            st.error(
                f"Missing evaluation columns: {missing_evaluation}"
            )

        else:

            results = test_results.copy()

            results["League"] = (
                results["league"]
                .map(LEAGUE_NAMES)
                .fillna(results["league"])
            )

            results["Model"] = results["model"].replace(
                {
                    "poisson_regression": "Poisson Regression",
                    "random_forest": "Random Forest",
                }
            )

            results["League"] = pd.Categorical(
                results["League"],
                categories=LEAGUE_ORDER,
                ordered=True,
            )

            results = results.sort_values(
                ["League", "Model"]
            )

            # Deliberately exclude any legacy 'selected' field.
            safe_columns = [
                "League",
                "Model",
                "home_goals_mae",
                "away_goals_mae",
                "combined_goals_mae",
                "scoreline_log_loss",
                "exact_score_accuracy",
                "test_matches",
            ]

            safe_results = results[safe_columns].rename(
                columns={
                    "home_goals_mae": "Home Goals MAE",
                    "away_goals_mae": "Away Goals MAE",
                    "combined_goals_mae": "Combined Goals MAE",
                    "scoreline_log_loss": "Scoreline Log Loss",
                    "exact_score_accuracy": "Exact Score Accuracy",
                    "test_matches": "Test Matches",
                }
            )

            st.markdown("#### Test Results Table")

            st.dataframe(
                safe_results.round(4),
                width="stretch",
                hide_index=True,
            )

            st.divider()

            st.markdown("#### Combined Goals MAE Comparison")

            mae_chart = px.bar(
                results,
                x="League",
                y="combined_goals_mae",
                color="Model",
                barmode="group",
                text_auto=".3f",
                labels={
                    "combined_goals_mae": "Combined Goals MAE",
                },
            )

            mae_chart.update_layout(
                xaxis_title="",
                yaxis_title="Combined Goals MAE",
                legend_title="",
            )

            st.plotly_chart(
                mae_chart,
                width="stretch",
            )

            st.caption(
                "Lower MAE indicates smaller average goal-prediction errors."
            )

            st.markdown("#### Scoreline Log Loss Comparison")

            log_chart = px.bar(
                results,
                x="League",
                y="scoreline_log_loss",
                color="Model",
                barmode="group",
                text_auto=".3f",
                labels={
                    "scoreline_log_loss": "Scoreline Log Loss",
                },
            )

            log_chart.update_layout(
                xaxis_title="",
                yaxis_title="Scoreline Log Loss",
                legend_title="",
            )

            st.plotly_chart(
                log_chart,
                width="stretch",
            )

            st.caption(
                "Lower log loss indicates better probabilistic "
                "scoreline predictions."
            )

            st.markdown("#### Exact Score Accuracy")

            accuracy_chart = px.bar(
                results,
                x="League",
                y="exact_score_accuracy",
                color="Model",
                barmode="group",
                text_auto=".3f",
                labels={
                    "exact_score_accuracy": "Exact Score Accuracy",
                },
            )

            accuracy_chart.update_layout(
                xaxis_title="",
                yaxis_title="Exact Score Accuracy",
                yaxis_tickformat=".0%",
                legend_title="",
            )

            st.plotly_chart(
                accuracy_chart,
                width="stretch",
            )

            st.caption(
                "Exact-score accuracy is the proportion of "
                "test matches for which the most likely predicted "
                "scoreline exactly matched the recorded score."
            )


# ============================================================
# TAB 4: METHODOLOGY
# ============================================================

with methodology_tab:

    st.subheader("Model Architecture")

    st.markdown(
        """
        The system uses five separate league-specific goal
        prediction models.

        | League | Selected model |
        |---|---|
        | Premier League | Poisson Regression |
        | La Liga | Poisson Regression |
        | Bundesliga | Poisson Regression |
        | Serie A | Poisson Regression |
        | Ligue 1 | Poisson Regression |

        Model selection is based on validation performance.

        ### Prediction outputs

        - Expected home goals.
        - Expected away goals.
        - Independent Poisson scoreline probabilities.
        - Derived home, draw and away probabilities.
        - Three most likely scorelines.

        ### Evaluation methodology

        - Chronological training, validation and test splits.
        - Test datasets kept separate from model fitting.
        - Home-goal MAE.
        - Away-goal MAE.
        - Combined goal MAE.
        - Scoreline log loss.
        - Exact-score accuracy.

        ### Important statistical limitations

        The scoreline distribution assumes independent Poisson
        goal counts for the two teams.

        The home, draw and away probabilities are derived from
        that scoreline distribution. They are not generated
        by an independent outcome classifier.

        The scoreline probabilities are statistical estimates,
        not guaranteed match results.
        """
    )

    st.subheader("Prediction Data")

    st.write(
        f"Total fixtures currently loaded: {len(predictions):,}"
    )

    st.write(
        f"Total detailed scoreline records loaded: {len(scorelines):,}"
    )

    st.write(
        f"League count: {predictions['league_display'].nunique()}"
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Five-League Goal Prediction System | 2026/27"
)

st.caption(
    "Premier League | La Liga | Bundesliga | Serie A | Ligue 1"
)