
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from scipy.optimize import minimize
from scipy.stats import poisson

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "modeling"
MODEL_DIR = PROJECT_ROOT / "models"
EVALUATION_DIR = MODEL_DIR / "evaluation"

TRAIN_FILE = DATA_DIR / "goal_train.csv"
VALIDATION_FILE = DATA_DIR / "goal_validation.csv"

MAX_GOALS = 10

TIME_DECAY = 0.0018

# Wider search range for Dixon-Coles low-score correction.
RHO_LIMIT = 0.15

OPTIMIZER_OPTIONS = {
    "maxiter": 5000,
    "maxfun": 300000,
    "maxls": 50,
    "ftol": 1e-10,
}

REQUIRED_COLUMNS = [
    "match_date",
    "home_team",
    "away_team",
    "full_time_home_goals",
    "full_time_away_goals",
]

RESULT_LABELS = ["H", "D", "A"]


# ============================================================
# DATA LOADING
# ============================================================

def load_data():
    print("Loading goal-modelling datasets...")

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(TRAIN_FILE)

    if not VALIDATION_FILE.exists():
        raise FileNotFoundError(VALIDATION_FILE)

    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VALIDATION_FILE)

    for name, frame in [
        ("Training", train),
        ("Validation", validation),
    ]:
        missing = [
            column
            for column in REQUIRED_COLUMNS
            if column not in frame.columns
        ]

        if missing:
            raise ValueError(
                f"{name} data is missing columns: {missing}"
            )

        frame["match_date"] = pd.to_datetime(
            frame["match_date"],
            errors="coerce",
        )

        frame["full_time_home_goals"] = pd.to_numeric(
            frame["full_time_home_goals"],
            errors="coerce",
        )

        frame["full_time_away_goals"] = pd.to_numeric(
            frame["full_time_away_goals"],
            errors="coerce",
        )

        if frame[REQUIRED_COLUMNS].isnull().any().any():
            raise ValueError(
                f"{name} data contains missing required values."
            )

        if (
            (frame["full_time_home_goals"] < 0).any()
            or (frame["full_time_away_goals"] < 0).any()
        ):
            raise ValueError(
                f"{name} data contains negative goal counts."
            )

        if (
            (frame["full_time_home_goals"] % 1 != 0).any()
            or (frame["full_time_away_goals"] % 1 != 0).any()
        ):
            raise ValueError(
                f"{name} data contains non-integer goal counts."
            )

        if (
            (frame["home_team"] == frame["away_team"]).any()
        ):
            raise ValueError(
                f"{name} data contains a team playing itself."
            )

    train = train.sort_values(
        "match_date"
    ).reset_index(drop=True)

    validation = validation.sort_values(
        "match_date"
    ).reset_index(drop=True)

    print(f"Training matches: {len(train):,}")
    print(f"Validation matches: {len(validation):,}")

    return train, validation


# ============================================================
# TEAM INDEXING
# ============================================================

def prepare_team_indices(train, validation):
    # Only estimate strengths for teams with training matches.

    teams = sorted(
        set(train["home_team"])
        | set(train["away_team"])
    )

    team_to_index = {
        team: index
        for index, team in enumerate(teams)
    }

    validation_teams = (
        set(validation["home_team"])
        | set(validation["away_team"])
    )

    new_teams = sorted(
        validation_teams - set(teams)
    )

    if new_teams:
        print(
            "\nNew validation teams "
            "(neutral initial strengths):"
        )

        for team in new_teams:
            print(f"  - {team}")

    unknown_index = len(teams)

    def get_indices(frame):
        home = (
            frame["home_team"]
            .map(team_to_index)
            .fillna(unknown_index)
            .to_numpy(dtype=int)
        )

        away = (
            frame["away_team"]
            .map(team_to_index)
            .fillna(unknown_index)
            .to_numpy(dtype=int)
        )

        return home, away

    return (
        teams,
        team_to_index,
        get_indices(train),
        get_indices(validation),
    )


# ============================================================
# TIME DECAY
# ============================================================

def make_time_weights(dates):
    dates = pd.to_datetime(dates)

    latest_date = dates.max()

    age_days = (
        latest_date - dates
    ).dt.days.to_numpy(dtype=float)

    weights = np.exp(
        -TIME_DECAY * age_days
    )

    # Average weight of 1 improves numerical scaling.
    weights = weights / weights.mean()

    return weights


# ============================================================
# PARAMETER HANDLING
# ============================================================

def unpack_parameters(
    parameters,
    number_of_teams,
    use_dc,
):
    n = number_of_teams

    attack_parameters = parameters[:n - 1]

    defence_parameters = parameters[
        n - 1:2 * (n - 1)
    ]

    attack = np.append(
        attack_parameters,
        -np.sum(attack_parameters),
    )

    defence = np.append(
        defence_parameters,
        -np.sum(defence_parameters),
    )

    home_intercept = parameters[2 * (n - 1)]

    away_intercept = parameters[2 * (n - 1) + 1]

    rho = (
        parameters[2 * (n - 1) + 2]
        if use_dc
        else 0.0
    )

    return (
        attack,
        defence,
        home_intercept,
        away_intercept,
        rho,
    )


# ============================================================
# EXPECTED GOAL RATES
# ============================================================

def calculate_rates(
    parameters,
    home_indices,
    away_indices,
    number_of_teams,
    use_dc,
):
    (
        attack,
        defence,
        home_intercept,
        away_intercept,
        rho,
    ) = unpack_parameters(
        parameters,
        number_of_teams,
        use_dc,
    )

    # Unseen teams receive neutral attack and defence.
    attack = np.append(attack, 0.0)
    defence = np.append(defence, 0.0)

    log_home_rate = (
        home_intercept
        + attack[home_indices]
        - defence[away_indices]
    )

    log_away_rate = (
        away_intercept
        + attack[away_indices]
        - defence[home_indices]
    )

    home_rate = np.exp(
        np.clip(log_home_rate, -2.0, 1.5)
    )

    away_rate = np.exp(
        np.clip(log_away_rate, -2.0, 1.5)
    )

    return home_rate, away_rate, rho


# ============================================================
# DIXON-COLES CORRECTION
# ============================================================

def dixon_coles_tau(
    home_goals,
    away_goals,
    home_rate,
    away_rate,
    rho,
):
    tau = np.ones(
        len(home_goals),
        dtype=float,
    )

    mask_00 = (
        (home_goals == 0)
        & (away_goals == 0)
    )

    mask_01 = (
        (home_goals == 0)
        & (away_goals == 1)
    )

    mask_10 = (
        (home_goals == 1)
        & (away_goals == 0)
    )

    mask_11 = (
        (home_goals == 1)
        & (away_goals == 1)
    )

    tau[mask_00] = (
        1
        - home_rate[mask_00]
        * away_rate[mask_00]
        * rho
    )

    tau[mask_01] = (
        1
        + home_rate[mask_01] * rho
    )

    tau[mask_10] = (
        1
        + away_rate[mask_10] * rho
    )

    tau[mask_11] = 1 - rho

    return tau


# ============================================================
# NEGATIVE LOG LIKELIHOOD
# ============================================================

def negative_log_likelihood(
    parameters,
    home_indices,
    away_indices,
    home_goals,
    away_goals,
    weights,
    number_of_teams,
    use_dc,
):
    home_rate, away_rate, rho = calculate_rates(
        parameters,
        home_indices,
        away_indices,
        number_of_teams,
        use_dc,
    )

    log_probability = (
        poisson.logpmf(home_goals, home_rate)
        + poisson.logpmf(away_goals, away_rate)
    )

    if use_dc:
        tau = dixon_coles_tau(
            home_goals,
            away_goals,
            home_rate,
            away_rate,
            rho,
        )

        if (
            not np.isfinite(tau).all()
            or (tau <= 0).any()
        ):
            return 1e12

        log_probability += np.log(tau)

    if not np.isfinite(log_probability).all():
        return 1e12

    regularisation = (
        0.01 * np.sum(parameters ** 2)
    )

    loss = -np.sum(
        weights * log_probability
    )

    return float(loss + regularisation)


# ============================================================
# MODEL TRAINING
# ============================================================

def fit_model(
    train,
    teams,
    train_indices,
    use_dc,
    model_name,
):
    number_of_teams = len(teams)

    home_indices, away_indices = train_indices

    home_goals = train[
        "full_time_home_goals"
    ].to_numpy(dtype=int)

    away_goals = train[
        "full_time_away_goals"
    ].to_numpy(dtype=int)

    weights = make_time_weights(
        train["match_date"]
    )

    average_home_goals = max(
        train["full_time_home_goals"].mean(),
        0.1,
    )

    average_away_goals = max(
        train["full_time_away_goals"].mean(),
        0.1,
    )

    initial_parameters = np.zeros(
        2 * (number_of_teams - 1)
        + 2
        + int(use_dc),
        dtype=float,
    )

    initial_parameters[
        2 * (number_of_teams - 1)
    ] = np.log(average_home_goals)

    initial_parameters[
        2 * (number_of_teams - 1) + 1
    ] = np.log(average_away_goals)

    bounds = (
        [(-1.5, 1.5)]
        * (2 * (number_of_teams - 1))
        + [(-1.0, 2.0), (-1.0, 2.0)]
    )

    if use_dc:
        bounds.append(
            (-RHO_LIMIT, RHO_LIMIT)
        )

    print(f"\nOptimising {model_name} model...")

    result = minimize(
        negative_log_likelihood,
        initial_parameters,
        args=(
            home_indices,
            away_indices,
            home_goals,
            away_goals,
            weights,
            number_of_teams,
            use_dc,
        ),
        method="L-BFGS-B",
        bounds=bounds,
        options=OPTIMIZER_OPTIONS,
    )

    print(f"Optimiser status: {result.message}")
    print(f"Iterations: {result.nit}")
    print(f"Function evaluations: {result.nfev}")
    print(f"Final objective: {result.fun:.4f}")

    if not np.isfinite(result.fun):
        raise RuntimeError(
            f"{model_name} optimisation produced "
            "an invalid objective."
        )

    if not result.success:
        raise RuntimeError(
            f"{model_name} optimisation did not converge: "
            f"{result.message}"
        )

    (
        attack,
        defence,
        home_intercept,
        away_intercept,
        rho,
    ) = unpack_parameters(
        result.x,
        number_of_teams,
        use_dc,
    )

    print(f"Estimated rho: {rho:.5f}")

    if use_dc and abs(rho) >= RHO_LIMIT * 0.999:
        print(
            "WARNING: rho is close to its permitted "
            "boundary. Consider checking its stability."
        )

    return {
        "model_name": model_name,
        "parameters": result.x,
        "teams": teams,
        "team_to_index": {
            team: index
            for index, team in enumerate(teams)
        },
        "number_of_teams": number_of_teams,
        "use_dixon_coles": use_dc,
        "home_intercept": home_intercept,
        "away_intercept": away_intercept,
        "rho": rho,
        "attack": attack,
        "defence": defence,
        "optimiser_message": str(result.message),
        "optimiser_iterations": int(result.nit),
        "optimiser_function_evaluations": int(result.nfev),
        "training_matches": len(train),
    }


# ============================================================
# SCORELINE PROBABILITIES
# ============================================================

def scoreline_probabilities(
    home_rate,
    away_rate,
    rho,
    use_dc,
):
    goal_values = np.arange(
        MAX_GOALS + 1
    )

    home_pmf = poisson.pmf(
        goal_values[None, :],
        home_rate[:, None],
    )

    away_pmf = poisson.pmf(
        goal_values[None, :],
        away_rate[:, None],
    )

    score_matrix = (
        home_pmf[:, :, None]
        * away_pmf[:, None, :]
    )

    if use_dc:
        score_matrix[:, 0, 0] *= (
            1
            - home_rate * away_rate * rho
        )

        score_matrix[:, 0, 1] *= (
            1 + home_rate * rho
        )

        score_matrix[:, 1, 0] *= (
            1 + away_rate * rho
        )

        score_matrix[:, 1, 1] *= (
            1 - rho
        )

    totals = score_matrix.sum(
        axis=(1, 2)
    )

    if (
        not np.isfinite(totals).all()
        or (totals <= 0).any()
    ):
        raise ValueError(
            "Invalid scoreline probability totals."
        )

    score_matrix /= totals[:, None, None]

    home_mask = (
        goal_values[:, None]
        > goal_values[None, :]
    )

    draw_mask = (
        goal_values[:, None]
        == goal_values[None, :]
    )

    away_mask = (
        goal_values[:, None]
        < goal_values[None, :]
    )

    probabilities = np.column_stack([
        score_matrix[:, home_mask].sum(axis=1),
        score_matrix[:, draw_mask].sum(axis=1),
        score_matrix[:, away_mask].sum(axis=1),
    ])

    return probabilities, score_matrix


# ============================================================
# PREDICTIONS
# ============================================================

def predict_probabilities(model, frame):
    team_to_index = model["team_to_index"]

    unknown_index = model["number_of_teams"]

    home_indices = (
        frame["home_team"]
        .map(team_to_index)
        .fillna(unknown_index)
        .to_numpy(dtype=int)
    )

    away_indices = (
        frame["away_team"]
        .map(team_to_index)
        .fillna(unknown_index)
        .to_numpy(dtype=int)
    )

    home_rate, away_rate, rho = calculate_rates(
        model["parameters"],
        home_indices,
        away_indices,
        model["number_of_teams"],
        model["use_dixon_coles"],
    )

    probabilities, score_matrix = (
        scoreline_probabilities(
            home_rate,
            away_rate,
            rho,
            model["use_dixon_coles"],
        )
    )

    return (
        probabilities,
        home_rate,
        away_rate,
        score_matrix,
    )


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_model(model, validation):
    (
        probabilities,
        home_rate,
        away_rate,
        _,
    ) = predict_probabilities(
        model,
        validation,
    )

    actual_home = validation[
        "full_time_home_goals"
    ].to_numpy(dtype=int)

    actual_away = validation[
        "full_time_away_goals"
    ].to_numpy(dtype=int)

    actual = np.where(
        actual_home > actual_away,
        "H",
        np.where(
            actual_home < actual_away,
            "A",
            "D",
        ),
    )

    predicted_indices = np.argmax(
        probabilities,
        axis=1,
    )

    labels = np.array(
        RESULT_LABELS
    )

    predicted = labels[predicted_indices]

    # sklearn orders string labels lexicographically:
    # A, D, H. Reorder probability columns accordingly.
    ordered_probabilities = probabilities[:, [2, 1, 0]]

    actual_numeric = np.array([
        {"H": 0, "D": 1, "A": 2}[result]
        for result in actual
    ])

    actual_one_hot = np.eye(3)[
        actual_numeric
    ]

    metrics = {
        "accuracy": float(
            accuracy_score(actual, predicted)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                actual,
                predicted,
            )
        ),

        "macro_f1": float(
            f1_score(
                actual,
                predicted,
                labels=RESULT_LABELS,
                average="macro",
                zero_division=0,
            )
        ),

        "log_loss": float(
            log_loss(
                actual,
                ordered_probabilities,
                labels=["A", "D", "H"],
            )
        ),

        "multiclass_brier_score": float(
            np.mean(
                np.sum(
                    (
                        probabilities - actual_one_hot
                    ) ** 2,
                    axis=1,
                )
            )
        ),

        "confusion_matrix": confusion_matrix(
            actual,
            predicted,
            labels=RESULT_LABELS,
        ).tolist(),

        "home_win_predictions": int(
            np.sum(predicted == "H")
        ),

        "draw_predictions": int(
            np.sum(predicted == "D")
        ),

        "away_win_predictions": int(
            np.sum(predicted == "A")
        ),

        "actual_home_wins": int(
            np.sum(actual == "H")
        ),

        "actual_draws": int(
            np.sum(actual == "D")
        ),

        "actual_away_wins": int(
            np.sum(actual == "A")
        ),
    }

    predictions = validation[
        [
            "match_date",
            "home_team",
            "away_team",
            "full_time_home_goals",
            "full_time_away_goals",
        ]
    ].copy()

    predictions["actual_result"] = actual
    predictions["predicted_result"] = predicted

    predictions["home_win_probability"] = (
        probabilities[:, 0]
    )

    predictions["draw_probability"] = (
        probabilities[:, 1]
    )

    predictions["away_win_probability"] = (
        probabilities[:, 2]
    )

    predictions["expected_home_goals"] = home_rate
    predictions["expected_away_goals"] = away_rate

    return metrics, predictions


# ============================================================
# REPORTING
# ============================================================

def print_results(name, metrics):
    print("\n" + "=" * 60)
    print(f"{name.upper()} VALIDATION RESULTS")
    print("=" * 60)

    print(
        f"Accuracy:          {metrics['accuracy']:.4f}"
    )

    print(
        f"Balanced accuracy: "
        f"{metrics['balanced_accuracy']:.4f}"
    )

    print(
        f"Macro F1:           {metrics['macro_f1']:.4f}"
    )

    print(
        f"Log loss:           {metrics['log_loss']:.4f}"
    )

    print(
        f"Brier score:        "
        f"{metrics['multiclass_brier_score']:.4f}"
    )

    print("\nPredicted outcomes:")

    print(
        f"Home wins: {metrics['home_win_predictions']}"
    )

    print(
        f"Draws:     {metrics['draw_predictions']}"
    )

    print(
        f"Away wins: {metrics['away_win_predictions']}"
    )

    print("\nConfusion matrix (H, D, A):")

    print(
        np.array(
            metrics["confusion_matrix"]
        )
    )


# ============================================================
# MAIN
# ============================================================

def main():
    warnings.filterwarnings(
        "ignore",
        category=RuntimeWarning,
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    EVALUATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    train, validation = load_data()

    (
        teams,
        team_to_index,
        train_indices,
        validation_indices,
    ) = prepare_team_indices(
        train,
        validation,
    )

    print(
        f"\nUnique training teams: {len(teams)}"
    )

    print(
        f"Time-decay rate: {TIME_DECAY}"
    )

    # --------------------------------------------------------
    # Independent Poisson
    # --------------------------------------------------------

    poisson_model = fit_model(
        train=train,
        teams=teams,
        train_indices=train_indices,
        use_dc=False,
        model_name="Independent Poisson",
    )

    poisson_metrics, poisson_predictions = (
        evaluate_model(
            poisson_model,
            validation,
        )
    )

    print_results(
        "Independent Poisson",
        poisson_metrics,
    )

    joblib.dump(
        poisson_model,
        MODEL_DIR / "poisson_model.joblib",
    )

    poisson_predictions.to_csv(
        EVALUATION_DIR
        / "poisson_validation_predictions.csv",
        index=False,
    )

    with open(
        MODEL_DIR / "poisson_validation_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            poisson_metrics,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # Dixon-Coles
    # --------------------------------------------------------

    dixon_coles_model = fit_model(
        train=train,
        teams=teams,
        train_indices=train_indices,
        use_dc=True,
        model_name="Dixon-Coles",
    )

    dc_metrics, dc_predictions = evaluate_model(
        dixon_coles_model,
        validation,
    )

    print_results(
        "Dixon-Coles",
        dc_metrics,
    )

    joblib.dump(
        dixon_coles_model,
        MODEL_DIR / "dixon_coles_model.joblib",
    )

    dc_predictions.to_csv(
        EVALUATION_DIR
        / "dixon_coles_validation_predictions.csv",
        index=False,
    )

    with open(
        MODEL_DIR / "dixon_coles_validation_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            dc_metrics,
            file,
            indent=4,
        )

    # --------------------------------------------------------
    # Comparison
    # --------------------------------------------------------

    comparison = {
        "independent_poisson": poisson_metrics,
        "dixon_coles": dc_metrics,
    }

    with open(
        EVALUATION_DIR / "goal_models_comparison.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            comparison,
            file,
            indent=4,
        )

    comparison_table = pd.DataFrame([
        {
            "Model": "Independent Poisson",
            **{
                key: poisson_metrics[key]
                for key in [
                    "accuracy",
                    "balanced_accuracy",
                    "macro_f1",
                    "log_loss",
                    "multiclass_brier_score",
                ]
            },
        },
        {
            "Model": "Dixon-Coles",
            **{
                key: dc_metrics[key]
                for key in [
                    "accuracy",
                    "balanced_accuracy",
                    "macro_f1",
                    "log_loss",
                    "multiclass_brier_score",
                ]
            },
        },
    ])

    print("\n" + "=" * 70)
    print("GOAL MODEL COMPARISON")
    print("=" * 70)

    print(
        comparison_table.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nSaved models:")
    print(
        MODEL_DIR / "poisson_model.joblib"
    )
    print(
        MODEL_DIR / "dixon_coles_model.joblib"
    )

    print("\nSaved evaluation results:")
    print(EVALUATION_DIR)

    print(
        "\nGoal-model training and evaluation completed."
    )


if __name__ == "__main__":
    main()
