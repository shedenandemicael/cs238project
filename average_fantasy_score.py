import os
import pandas as pd
from utils import filter_out_playoffs


def _to_numeric(series: pd.Series) -> pd.Series:
    """Convert a pandas Series to numeric, coercing errors to 0.0."""
    return pd.to_numeric(series, errors="coerce").fillna(0.0)


def main():
    base_dir = os.path.dirname(__file__)
    stats_path = os.path.join(base_dir, "data", "PlayerStatistics2000.csv")
    out_path = os.path.join(base_dir, "data", "PlayerFantasy2000.csv")

    df = pd.read_csv(stats_path)
    df = filter_out_playoffs(df)

    # Vectorized fantasy score using ESPN "new default system"
    pts = _to_numeric(df["points"])
    tpm = _to_numeric(df["threePointersMade"])
    fga = _to_numeric(df["fieldGoalsAttempted"])
    fgm = _to_numeric(df["fieldGoalsMade"])
    fta = _to_numeric(df["freeThrowsAttempted"])
    ftm = _to_numeric(df["freeThrowsMade"])
    reb = _to_numeric(df["reboundsTotal"])
    ast = _to_numeric(df["assists"])
    stl = _to_numeric(df["steals"])
    blk = _to_numeric(df["blocks"])
    tov = _to_numeric(df["turnovers"])

    df["fantasyScore"] = (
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

    # Compute season from gameDateTimeEst using robust string slicing (handles both seen formats)
    gd = df["gameDateTimeEst"].astype(str).str.strip()
    years = pd.to_numeric(gd.str.slice(0, 4), errors="coerce")
    months = pd.to_numeric(gd.str.slice(5, 7), errors="coerce")
    df["season"] = years.where(months >= 10, years - 1).astype("Int64")

    # Build playerName
    first = df["firstName"].fillna("").astype(str).str.strip()
    last = df["lastName"].fillna("").astype(str).str.strip()
    df["playerName"] = (first + " " + last).str.strip()

    # Aggregate by player (personId) and season; retain a stable name per player
    name_map = df.drop_duplicates(subset=["personId"])[["personId", "playerName"]]
    grouped = df.groupby(["personId", "season"], dropna=False).agg(
        totalFantasyScore=("fantasyScore", "sum"),
        numGames=("fantasyScore", "size"),
    ).reset_index()
    result = grouped.merge(name_map, on="personId", how="left")

    # Arrange and write output
    result = result[["personId", "playerName", "season", "totalFantasyScore", "numGames"]]
    result.to_csv(out_path, index=False)


if __name__ == "__main__":
    main()


