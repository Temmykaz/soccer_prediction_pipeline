from pathlib import Path
from collections import Counter
from difflib import SequenceMatcher
import re
import unicodedata
import pandas as pd


UNMATCHED_FILE = Path(
    "data/goal_prediction/xg_data/reports/"
    "matching_audit/unmatched_goal_fixtures.csv"
)

XG_FILE = Path(
    "data/goal_prediction/xg_data/processed/xgtables/"
    "historical_rolling/"
    "five_league_historical_xg_rolling_2017_2025.csv"
)

OUTPUT_DIR = Path(
    "data/goal_prediction/xg_data/reports/"
    "matching_audit"
)

LEAGUE_SLUGS = {
    "epl": "epl",
    "laliga": "la-liga",
    "bundesliga": "bundesliga",
    "serie_a": "serie-a",
    "ligue_1": "ligue-1",
}


def normalize_team(value):
    if pd.isna(value):
        return ""

    value = str(value).strip().casefold()
    value = unicodedata.normalize("NFKD", value)

    value = "".join(
        char for char in value
        if not unicodedata.combining(char)
    )

    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def similarity(a, b):
    return SequenceMatcher(
        None,
        normalize_team(a),
        normalize_team(b)
    ).ratio()


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 95)
    print("HISTORICAL XG TEAM-NAME RECONCILIATION AUDIT")
    print("=" * 95)

    unmatched = pd.read_csv(UNMATCHED_FILE)
    xg = pd.read_csv(XG_FILE)

    required_unmatched = [
        "league",
        "home_team",
        "away_team",
    ]

    required_xg = [
        "league_slug",
        "home",
        "away",
    ]

    for column in required_unmatched:
        if column not in unmatched.columns:
            raise ValueError(
                f"Missing unmatched report column: {column}"
            )

    for column in required_xg:
        if column not in xg.columns:
            raise ValueError(
                f"Missing historical xG column: {column}"
            )

    results = []

    for league, slug in LEAGUE_SLUGS.items():

        print("\n" + "=" * 95)
        print("LEAGUE:", league)
        print("=" * 95)

        league_unmatched = unmatched[
            unmatched["league"] == league
        ].copy()

        league_xg = xg[
            xg["league_slug"] == slug
        ].copy()

        if league_unmatched.empty or league_xg.empty:
            print("No data available.")
            continue

        # Count how often each team appears in unmatched fixtures.
        goal_counts = Counter()

        for team in league_unmatched["home_team"].dropna():
            goal_counts[str(team).strip()] += 1

        for team in league_unmatched["away_team"].dropna():
            goal_counts[str(team).strip()] += 1

        # All historical xG team names for this league.
        xg_teams = sorted(
            set(league_xg["home"].dropna().astype(str))
            | set(league_xg["away"].dropna().astype(str))
        )

        xg_normalized = {
            normalize_team(team): team
            for team in xg_teams
        }

        print("Unmatched goal-team names:", len(goal_counts))
        print("Historical xG team names:", len(xg_teams))

        for goal_team, occurrences in goal_counts.most_common():

            normalized_goal = normalize_team(goal_team)

            exact_name = xg_normalized.get(
                normalized_goal,
                ""
            )

            candidates = []

            for xg_team in xg_teams:

                score = similarity(goal_team, xg_team)

                candidates.append({
                    "name": xg_team,
                    "similarity": score,
                })

            candidates.sort(
                key=lambda item: item["similarity"],
                reverse=True
            )

            top_candidates = candidates[:5]

            record = {
                "league": league,
                "goal_team_name": goal_team,
                "unmatched_appearances": occurrences,
                "exact_normalized_xg_name_exists": bool(exact_name),
                "exact_xg_name": exact_name,
            }

            for i in range(5):

                if i < len(top_candidates):
                    candidate = top_candidates[i]

                    record[f"candidate_{i+1}"] = candidate["name"]
                    record[f"similarity_{i+1}"] = round(
                        candidate["similarity"],
                        4
                    )
                else:
                    record[f"candidate_{i+1}"] = ""
                    record[f"similarity_{i+1}"] = None

            results.append(record)

            print(
                f"\n{goal_team} "
                f"({occurrences} unmatched appearances)"
            )

            if exact_name:
                print(
                    "  Exact normalized xG name:",
                    exact_name
                )

            for i, candidate in enumerate(top_candidates, start=1):
                print(
                    f"  {i}. {candidate['name']}"
                    f" | similarity={candidate['similarity']:.3f}"
                )

    output = pd.DataFrame(results)

    output = output.sort_values(
        ["league", "unmatched_appearances"],
        ascending=[True, False]
    )

    output_file = (
        OUTPUT_DIR /
        "team_name_reconciliation_candidates.csv"
    )

    output.to_csv(output_file, index=False)

    print("\n" + "=" * 95)
    print("RECONCILIATION AUDIT COMPLETE")
    print("=" * 95)

    print("Candidate records:", len(output))
    print("Output file:", output_file)

    print("\nIMPORTANT:")
    print("- No team names were changed.")
    print("- No aliases were automatically accepted.")
    print("- No fixture matching was modified.")
    print("- Original datasets and models remain untouched.")


if __name__ == "__main__":
    main()

