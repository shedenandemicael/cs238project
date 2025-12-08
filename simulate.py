import sys
import pandas as pd
import os
import argparse
from utils import RosterTag
import random
from typing import Callable, List, Dict
import matplotlib.pyplot as plt
import copy
from policy import baseline_policy, inactive_policy


def initialize_state(
    box_score_df: pd.DataFrame,
    players_df: pd.DataFrame,
    season: int,
    fantasy_prev_totals: pd.DataFrame,
) -> dict:
    """
    Allocate players into three buckets using previous-season totals:
      - Top 36 (by previous season total fantasy score among players in box_score_df)
        -> randomly choose 3 as OURS, remaining 33 as OTHERS
      - Everyone else -> WAIVER
    Keys are personId (as strings) to avoid name collisions.
    """
    # Candidate pool from box_score_df
    players = (
        box_score_df[["personId", "firstName", "lastName"]]
        .dropna(subset=["personId"])
        .assign(
            personId=lambda d: d["personId"].astype(str).str.strip(),
            firstName=lambda d: d["firstName"].fillna("").astype(str).str.strip(),
            lastName=lambda d: d["lastName"].fillna("").astype(str).str.strip(),
        )
        .drop_duplicates(subset=["personId"])
    )
    pid_to_score = (
        fantasy_prev_totals.assign(personId=lambda d: d["personId"].astype(str).str.strip())
        .groupby("personId", dropna=False)["totalFantasyScore"]
        .max()
        .to_dict()
    )

    players["prevSeasonScore"] = players["personId"].map(pid_to_score).fillna(0.0)
    # Deterministic tie-break by personId
    top36 = players.sort_values(["prevSeasonScore", "personId"], ascending=[False, True]).head(36)
    top36_ids = top36["personId"].tolist()

    # Initialize all to WAIVER
    state = {pid: RosterTag.WAIVER for pid in players["personId"].tolist()}

    # Deterministic random selection of 3 "ours" from top36
    ours_ids = random.sample(top36_ids, k=min(3, len(top36_ids)))
    for pid in top36_ids:
        state[pid] = RosterTag.OTHERS
    for pid in ours_ids:
        state[pid] = RosterTag.OURS

    return state

def filter_by_season(season: int, box_score_df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a DataFrame with only games belonging to the given NBA season (4-digit start year).
    The input DataFrame must include a 'gameDateTimeEst' column containing ISO8601 timestamps.
    """
    # Handle multiple formats robustly by string-slicing YYYY and MM directly.
    # Works for both "YYYY-MM-DDTHH:MM:SSZ" and "YYYY-MM-DD HH:MM:SS" (and similar).
    gd = box_score_df["gameDateTimeEst"].astype(str).str.strip()
    years = pd.to_numeric(gd.str.slice(0, 4), errors="coerce")
    months = pd.to_numeric(gd.str.slice(5, 7), errors="coerce")
    season_year = years.where(months >= 10, years - 1)

    mask = season_year == season
    return box_score_df.loc[mask].copy()

def compute_fantasy_series(df: pd.DataFrame) -> pd.Series:
    """
    Compute per-row fantasy score series using the ESPN new default system.
    """
    def _n(col: str) -> pd.Series:
        col_series = df.get(col)
        if col_series is None:
            return pd.Series(0.0, index=df.index)
        return pd.to_numeric(col_series, errors="coerce").fillna(0.0)
    pts = _n("points")
    tpm = _n("threePointersMade")
    fga = _n("fieldGoalsAttempted")
    fgm = _n("fieldGoalsMade")
    fta = _n("freeThrowsAttempted")
    ftm = _n("freeThrowsMade")
    reb = _n("reboundsTotal")
    ast = _n("assists")
    stl = _n("steals")
    blk = _n("blocks")
    tov = _n("turnovers")
    return (
        pts * 1.0
        + tpm * 1.0
        + fga * -1.0
        + fgm * 2.0
        + fta * -1.0
        + ftm * 1.0
        + reb * 1.0
        + ast * 2.0
        + stl * 4.0
        + blk * 4.0
        + tov * -2.0
    )

def update_fantasy_points(day_df: pd.DataFrame, fantasy_points_to_date: dict) -> dict:
    """
    Compute fantasy score for each row in day_df and add to cumulative totals.
    Returns the updated fantasy_points_to_date mapping.
    """
    tmp = day_df.copy()
    tmp["fantasyScore"] = compute_fantasy_series(day_df)
    daily_points = tmp.groupby("personId")["fantasyScore"].sum().to_dict()
    for pid, add_points in daily_points.items():
        pid_str = str(pid)
        fantasy_points_to_date[pid_str] = fantasy_points_to_date.get(pid_str, 0.0) + float(add_points)
    return fantasy_points_to_date

def score(state: dict, day_df: pd.DataFrame) -> float:
    """
    Return the total fantasy points in day_df for players marked as OURS in state.
    """
    tmp = day_df.copy()
    tmp["fantasyScore"] = compute_fantasy_series(day_df)
    by_pid = tmp.groupby("personId")["fantasyScore"].sum().to_dict()
    ours_ids = {str(pid) for pid, tag in state.items() if tag == RosterTag.OURS}
    total = 0.0
    for pid, pts in by_pid.items():
        if str(pid) in ours_ids:
            total += float(pts)
    return total

def transition_state(selected_players: list, fantasy_points_to_date: dict, state: dict) -> dict:
    """
    Given current selections and cumulative points, produce a new roster state:
      - Mark all selected_players as OURS
      - Mark the 33 highest-scoring remaining players as OTHERS
      - Everyone else becomes WAIVER
    """
    selected_set = {str(pid) for pid in selected_players}
    all_ids = [str(pid) for pid in state.keys()]
    scored = [(pid, float(fantasy_points_to_date.get(pid, 0.0))) for pid in all_ids if pid not in selected_set]
    scored.sort(key=lambda x: (-x[1], x[0]))
    top_others = {pid for pid, _ in scored[:33]}

    new_state = {}
    for pid in all_ids:
        if pid in selected_set:
            new_state[pid] = RosterTag.OURS
        elif pid in top_others:
            new_state[pid] = RosterTag.OTHERS
        else:
            new_state[pid] = RosterTag.WAIVER
    return new_state

def simulate(
    initial_state: dict,
    box_score_df: pd.DataFrame,
    policy_fn: Callable[[dict, Dict[str, float]], List[str]],
) -> List[float]:
    """
    Run a season simulation with the provided policy.
    - initial_state: starting roster mapping personId -> RosterTag
    - box_score_df: DataFrame already filtered to a single season
    - policy_fn: function(state, fantasy_points_to_date) -> list[str] of selected players
    Returns a list of cumulative scores (one entry per game day) for this policy.
    """
    state = copy.deepcopy(initial_state)
    game_dt = pd.to_datetime(box_score_df["gameDateTimeEst"], errors="coerce", utc=True)
    unique_days = sorted([d for d in game_dt.dt.date.dropna().unique()])
    fantasy_points_to_date: Dict[str, float] = {str(pid): 0.0 for pid in state.keys()}
    cumulative_scores: List[float] = []
    total_score: float = 0.0
    for day in unique_days:
        day_df = box_score_df.loc[game_dt.dt.date == day]
        total_score += score(state, day_df)
        cumulative_scores.append(total_score)
        fantasy_points_to_date = update_fantasy_points(day_df, fantasy_points_to_date)
        selected_players = policy_fn(state, fantasy_points_to_date)
        state = transition_state(selected_players, fantasy_points_to_date, state)
    return cumulative_scores

def plot_scores(
    baseline_scores: List[float],
    comparison_scores: List[float],
    position: str,
    season: int,
    comparison_label: str = "Comparison policy",
) -> None:
    """
    Plot cumulative scores for baseline and a comparison policy on the same axes.
    """
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(baseline_scores)), baseline_scores, label="Baseline policy", linewidth=1.6)
    plt.plot(range(len(comparison_scores)), comparison_scores, label=comparison_label, linewidth=1.6)
    plt.xlabel("Game day index")
    plt.ylabel("Cumulative fantasy points")
    plt.title(f"Policy comparison - {position.capitalize()}s, season {season}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    # Print final average cumulative scores
    if baseline_scores and comparison_scores:
        print(
            f"Average final score - Baseline: {baseline_scores[-1]:.2f}, "
            f"{comparison_label}: {comparison_scores[-1]:.2f}"
        )
    plt.show()

def main():
    parser = argparse.ArgumentParser(description="NBA simulation utilities")
    parser.add_argument(
        "--position",
        "-p",
        required=True,
        choices=["guard", "forward", "center"],
        help="Player position group to load",
    )
    parser.add_argument(
        "--season",
        "-s",
        required=True,
        type=int,
        help="NBA season start year (4-digit), e.g., 2025 for 2025–26",
    )
    parser.add_argument(
        "--num_runs",
        "-n",
        type=int,
        default=1,
        help="Number of simulation runs to average (default: 1)",
    )
    args = parser.parse_args()

    position = args.position
    season = args.season
    num_runs = args.num_runs

    # Load position-season specific file (already filtered for playoffs and season)
    csv_file = os.path.join("data", f"PlayerStats_{position.capitalize()}s_{season}.csv")

    try:
        box_score_df = pd.read_csv(csv_file)
    except FileNotFoundError:
        print(f"Error: File '{csv_file}' not found.")
        print(f"\nMake sure you've run 'python clean_data.py' to generate position-season files.")
        print(f"Available files should be in format: PlayerStats_{{Position}}_{{Season}}.csv")
        print(f"Example: PlayerStats_Centers_2024.csv")
        sys.exit(1)
    except Exception as e:
        print(f"Error loading CSV file '{csv_file}': {e}")
        sys.exit(1)
        
    # Build previous-season totals by personId using PlayerFantasy2000.csv (direct by ID)
    prev_season = int(season) - 1
    fantasy_totals_path = os.path.join("data", "PlayerFantasy2000.csv")
    try:
        fantasy_all = pd.read_csv(fantasy_totals_path)
    except Exception as e:
        print(f"Error loading PlayerFantasy2000 file '{fantasy_totals_path}': {e}")
        sys.exit(1)
    fantasy_prev_totals = (
        fantasy_all.assign(
            personId=lambda d: d["personId"].astype(str).str.strip(),
            season=lambda d: pd.to_numeric(d["season"], errors="coerce").fillna(-1).astype(int),
            totalFantasyScore=lambda d: pd.to_numeric(d["totalFantasyScore"], errors="coerce").fillna(0.0),
        )
        .loc[lambda d: d["season"] == prev_season, ["personId", "totalFantasyScore"]]
        .groupby("personId", as_index=False)["totalFantasyScore"]
        .max()
    )

    players_df = pd.read_csv(os.path.join("data", "Players.csv"))

    # No filtering needed - file is already filtered for playoffs and season!

    state = initialize_state(box_score_df, players_df, season, fantasy_prev_totals)
    
    # Simulate both policies multiple times and average the cumulative trajectories
    baseline_sum: List[float] | None = None
    inactive_sum: List[float] | None = None
    for i in range(num_runs):
        # Fresh randomized initial state each run
        run_state = initialize_state(box_score_df, players_df, season, fantasy_prev_totals)
        baseline_scores = simulate(run_state, box_score_df, baseline_policy)
        inactive_scores = simulate(run_state, box_score_df, inactive_policy)
        if baseline_sum is None:
            baseline_sum = [0.0] * len(baseline_scores)
            inactive_sum = [0.0] * len(inactive_scores)
        baseline_sum = [s + v for s, v in zip(baseline_sum, baseline_scores)]
        inactive_sum = [s + v for s, v in zip(inactive_sum, inactive_scores)]
        # Progress log every 10%
        pct = int(((i + 1) / max(1, num_runs)) * 100)
        if pct % 10 == 0 or (i + 1) == num_runs:
            print(f"Simulation progress: {pct}% ({i + 1}/{num_runs})")
    # Compute averages
    baseline_avg = [v / num_runs for v in (baseline_sum or [])]
    inactive_avg = [v / num_runs for v in (inactive_sum or [])]
    plot_scores(baseline_avg, inactive_avg, position, season, comparison_label="Inactive policy")


if __name__ == "__main__":
    main()