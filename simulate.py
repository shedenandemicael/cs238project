import sys
import pandas as pd
import os
import argparse
from utils import filter_out_playoffs, RosterTag
import random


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

def baseline_policy(state: dict, fantasy_points_to_date: dict, top_k: int = 3):
    """
    Select the top-3 players by fantasy points among those not marked as OTHERS.
    - state: mapping of personId -> RosterTag
    - fantasy_points_to_date: mapping of personId -> cumulative fantasy points up to a date
    Returns a list of personIds.
    """
    eligible = []
    for person_id, tag in state.items():
        if tag != RosterTag.OTHERS:
            score = fantasy_points_to_date.get(str(person_id), 0.0)
            eligible.append((str(person_id), float(score)))
    eligible.sort(key=lambda x: (-x[1], x[0]))
    return [pid for pid, _ in eligible[:top_k]]

def filter_by_season(season: int, box_score_df: pd.DataFrame) -> pd.DataFrame:
    """
    Return a DataFrame with only games belonging to the given NBA season (4-digit start year).
    The input DataFrame must include a 'gameDate' column containing ISO8601 timestamps.
    """
    # Handle multiple formats robustly by string-slicing YYYY and MM directly.
    # Works for both "YYYY-MM-DDTHH:MM:SSZ" and "YYYY-MM-DD HH:MM:SS" (and similar).
    gd = box_score_df["gameDate"].astype(str).str.strip()
    years = pd.to_numeric(gd.str.slice(0, 4), errors="coerce")
    months = pd.to_numeric(gd.str.slice(5, 7), errors="coerce")
    season_year = years.where(months >= 10, years - 1)

    mask = season_year == season
    return box_score_df.loc[mask].copy()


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
    args = parser.parse_args()

    position = args.position
    season = args.season

    csv_file = os.path.join("data", f"PlayerStatistics2000_{position.capitalize()}s.csv")

    try:
        box_score_df = pd.read_csv(csv_file)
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

    box_score_df = filter_out_playoffs(box_score_df)

    box_score_df = filter_by_season(season, box_score_df)

    state = initialize_state(box_score_df, players_df, season, fantasy_prev_totals)
    # Print the three players that are ours (playerId or player name)
    our_players = [k for k, v in state.items() if v == RosterTag.OURS]
    print("Our players:", our_players[:3])
    
if __name__ == "__main__":
    main()